"""Polite concurrent download of one main product image per item (resumable)."""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import DictConfig
from PIL import Image, UnidentifiedImageError

from genrec.common.config import load_config
from genrec.common.logging import get_logger

log = get_logger(__name__)

MAX_DOWNLOAD_BYTES = 20_000_000
PROGRESS_EVERY = 1000
RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
SAFE_ASIN = re.compile(r"[A-Za-z0-9_-]+")  # parent_asin becomes a file name: no path separators
MANIFEST_COLUMNS = ("item_idx", "parent_asin", "ok", "width", "height", "error")


def _row(item_idx: int, asin: str, ok: bool, width: int = 0, height: int = 0, error: str = ""):
    return {
        "item_idx": int(item_idx),
        "parent_asin": asin,
        "ok": ok,
        "width": int(width),
        "height": int(height),
        "error": error,
    }


def existing_image_size(path: Path) -> tuple[int, int] | None:
    """(width, height) of a valid JPEG at `path`, else None (missing or corrupt)."""
    if not path.is_file():
        return None
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:  # verify() invalidates the handle
            if im.format != "JPEG":
                return None
            return im.size
    except (OSError, UnidentifiedImageError, SyntaxError):
        return None


def encode_jpeg(data: bytes, dest: Path, max_side: int, quality: int) -> tuple[int, int]:
    """Decode `data`, convert to RGB, downscale so the longest side <= max_side, save JPEG.

    Raises OSError / UnidentifiedImageError / SyntaxError / ValueError /
    Image.DecompressionBombError on bad input.
    """
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        rgb = im.convert("RGB")
    rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    tmp = dest.with_name(dest.name + ".part")
    rgb.save(tmp, format="JPEG", quality=quality)
    os.replace(tmp, dest)
    return rgb.size


async def _fetch(
    session: aiohttp.ClientSession, url: str, retries: int, backoff_s: float
) -> tuple[bytes | None, str]:
    """GET with retry/back-off on network errors and transient HTTP statuses."""
    error = ""
    for attempt in range(retries + 1):
        if attempt:
            await asyncio.sleep(backoff_s * 2 ** (attempt - 1))
        try:
            async with session.get(url) as resp:
                if resp.status == 200:
                    if (resp.content_length or 0) > MAX_DOWNLOAD_BYTES:
                        return None, "too_large"
                    data = await resp.read()
                    if len(data) > MAX_DOWNLOAD_BYTES:
                        return None, "too_large"
                    return data, ""
                error = f"http_{resp.status}"
                if resp.status not in RETRY_STATUS:
                    return None, error
        except (aiohttp.ClientError, TimeoutError) as exc:
            error = f"{type(exc).__name__}"
    return None, error


async def _process_one(
    session: aiohttp.ClientSession, item: tuple[int, str, str | None], images_dir: Path, icfg
) -> dict[str, Any]:
    item_idx, asin, url = item
    if not SAFE_ASIN.fullmatch(asin):
        return _row(item_idx, asin, False, error="unsafe_asin")
    dest = images_dir / f"{asin}.jpg"
    size = await asyncio.to_thread(existing_image_size, dest)
    if size is not None:
        return _row(item_idx, asin, True, *size)
    if not url:
        return _row(item_idx, asin, False, error="no_image_url")
    data, error = await _fetch(session, url, int(icfg.retries), float(icfg.backoff_s))
    if data is None:
        return _row(item_idx, asin, False, error=error)
    try:
        width, height = await asyncio.to_thread(
            encode_jpeg, data, dest, int(icfg.max_side), int(icfg.jpeg_quality)
        )
    except (
        OSError,
        UnidentifiedImageError,
        SyntaxError,  # Pillow's PNG/other decoders raise it on corrupt streams
        ValueError,
        Image.DecompressionBombError,
    ) as exc:
        return _row(item_idx, asin, False, error=f"decode_error:{type(exc).__name__}")
    return _row(item_idx, asin, True, width, height)


async def download_images(
    items: Sequence[tuple[int, str, str | None]], images_dir: Path, icfg: DictConfig
) -> list[dict[str, Any]]:
    """Download/resize every (item_idx, parent_asin, url); returns manifest rows in input order.

    Never raises for a per-item failure: the failure reason lands in the manifest `error` column.
    """
    images_dir.mkdir(parents=True, exist_ok=True)
    timeout = aiohttp.ClientTimeout(total=float(icfg.timeout_s))
    connector = aiohttp.TCPConnector(limit=int(icfg.concurrency))
    headers = {"User-Agent": str(icfg.user_agent)}
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(len(items)):
        queue.put_nowait(i)
    results: list[dict[str, Any] | None] = [None] * len(items)
    done = 0

    async def worker(session: aiohttp.ClientSession) -> None:
        nonlocal done
        while True:
            try:
                i = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            results[i] = await _process_one(session, items[i], images_dir, icfg)
            done += 1
            if done % PROGRESS_EVERY == 0:
                n_ok = sum(1 for r in results if r is not None and r["ok"])
                log.info("images: %d/%d processed, %d ok", done, len(items), n_ok)

    async with aiohttp.ClientSession(
        timeout=timeout, connector=connector, headers=headers
    ) as session:
        n_workers = max(1, min(int(icfg.concurrency), len(items)))
        await asyncio.gather(*(worker(session) for _ in range(n_workers)))
    assert all(r is not None for r in results)
    return results  # type: ignore[return-value]


def select_items(items_df: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    """All items, or a seeded random subset of `limit` items that have an image URL."""
    if limit is None:
        return items_df
    pool = items_df[items_df["image_url"].notna()]
    if limit > len(pool):
        raise ValueError(f"images.limit={limit} exceeds the {len(pool)} items with an image URL")
    pick = np.random.default_rng(seed).choice(len(pool), size=limit, replace=False)
    return pool.iloc[np.sort(pick)]


def manifest_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))
    return df.astype(
        {
            "item_idx": "int32",
            "parent_asin": "str",
            "ok": "bool",
            "width": "int32",
            "height": "int32",
            "error": "str",
        }
    )


def write_manifest(df: pd.DataFrame, path: Path) -> None:
    """Write with plain `string` columns (pandas 3 would otherwise emit `large_string`)."""
    schema = pa.schema(
        [
            ("item_idx", pa.int32()),
            ("parent_asin", pa.string()),
            ("ok", pa.bool_()),
            ("width", pa.int32()),
            ("height", pa.int32()),
            ("error", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False), path)


def run_images(cfg: DictConfig) -> dict[str, Any]:
    processed = Path(cfg.data_dir) / "processed"
    items_df = pd.read_parquet(
        processed / "items.parquet", columns=["item_idx", "parent_asin", "image_url"]
    )
    limit = cfg.images.get("limit")
    sel = select_items(items_df, None if limit is None else int(limit), int(cfg.seed))
    work = [
        (int(i), str(a), None if pd.isna(u) else str(u))
        for i, a, u in zip(sel["item_idx"], sel["parent_asin"], sel["image_url"], strict=True)
    ]
    log.info("images: %d item(s) to check (limit=%s)", len(work), limit)
    rows = asyncio.run(download_images(work, Path(cfg.data_dir) / "images", cfg.images))
    manifest = manifest_frame(rows)
    write_manifest(manifest, processed / "image_manifest.parquet")
    errors = manifest.loc[~manifest["ok"], "error"].value_counts().to_dict()
    summary = {
        "n_items": len(manifest),
        "n_ok": int(manifest["ok"].sum()),
        "n_failed": int((~manifest["ok"]).sum()),
        "errors": errors,
        "limit": limit,
    }
    log.info("images done: %s", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config(argv, description="Download one main image per item")
    print(json.dumps(run_images(cfg), indent=2))


if __name__ == "__main__":
    main()
