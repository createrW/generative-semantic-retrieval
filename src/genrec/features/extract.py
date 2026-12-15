"""Extract SigLIP2 text and image embeddings for every item (`features/*`)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from genrec.common.config import config_to_dict, load_config
from genrec.common.device import get_device
from genrec.common.io import save_json
from genrec.common.logging import get_logger
from genrec.common.seed import seed_everything
from genrec.features.encoder import Encoder, Siglip2Encoder

log = get_logger(__name__)

DECODE_ERRORS = (
    OSError,
    UnidentifiedImageError,
    SyntaxError,
    ValueError,
    Image.DecompressionBombError,
)


class ImagePathDataset(Dataset):
    """`(index, RGB PIL image | None)`; None when the path is None, missing or undecodable."""

    def __init__(self, paths: Sequence[Path | None]) -> None:
        self.paths = list(paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[int, Image.Image | None]:
        path = self.paths[index]
        if path is None:
            return index, None
        try:
            with Image.open(path) as im:
                im.load()
                return index, im.convert("RGB")
        except DECODE_ERRORS as e:  # missing file (FileNotFoundError) or corrupt data
            log.warning("cannot decode %s: %s", path, e)
            return index, None


def _collate(batch: list[tuple[int, Image.Image | None]]) -> list[tuple[int, Image.Image | None]]:
    return batch  # keep PIL images in a plain list; the encoder owns the preprocessing


def _check_encoder_output(emb: np.ndarray, n: int, dim: int, what: str) -> None:
    if emb.shape != (n, dim) or emb.dtype != np.float32:
        raise ValueError(f"{what}: expected float32 [{n}, {dim}], got {emb.dtype} {emb.shape}")


def extract_text_embeddings(encoder: Encoder, texts: Sequence[str], batch_size: int) -> np.ndarray:
    """texts (length N) -> [N, D] float32, L2-normalized, in input order."""
    out = np.zeros((len(texts), encoder.dim), dtype=np.float32)
    for start in tqdm(range(0, len(texts), batch_size), desc="text", unit="batch"):
        chunk = list(texts[start : start + batch_size])
        emb = encoder.encode_text(chunk)
        _check_encoder_output(emb, len(chunk), encoder.dim, "encode_text")
        out[start : start + len(chunk)] = emb
    return out


def extract_image_embeddings(
    encoder: Encoder,
    image_paths: Sequence[Path | None],
    batch_size: int,
    num_workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    """image_paths (length N, None = no image) -> ([N, D] float32, mask [N] bool).

    Unreadable or missing files yield an all-zero row and mask False. Rows are scattered by
    item index, so the order of the DataLoader workers cannot shuffle them.
    """
    n = len(image_paths)
    emb = np.zeros((n, encoder.dim), dtype=np.float32)
    mask = np.zeros(n, dtype=bool)
    loader = DataLoader(
        ImagePathDataset(image_paths),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate,
    )
    for batch in tqdm(loader, desc="image", unit="batch"):
        ok = [(i, im) for i, im in batch if im is not None]
        if not ok:
            continue
        idx = np.asarray([i for i, _ in ok], dtype=np.int64)
        vec = encoder.encode_images([im for _, im in ok])
        _check_encoder_output(vec, len(ok), encoder.dim, "encode_images")
        emb[idx] = vec
        mask[idx] = True
    return emb, mask


def resolve_image_paths(
    items: pd.DataFrame,
    manifest: pd.DataFrame,
    images_dir: Path,
    allow_partial_manifest: bool = False,
) -> list[Path | None]:
    """One path (or None) per item row, aligned to `item_idx`. Manifest `ok=False` -> None.

    A manifest that does not cover every item (an unfinished or `images.limit` crawl) raises
    unless `allow_partial_manifest`; then the absent items are treated as having no image.
    """
    asin = items["parent_asin"].to_numpy()
    n = len(items)
    if not np.array_equal(items["item_idx"].to_numpy(), np.arange(n)):
        raise ValueError("items.parquet: item_idx must be exactly 0..N-1 in row order")
    if manifest["item_idx"].duplicated().any():
        raise ValueError("image_manifest.parquet: duplicate item_idx")
    if ((manifest["item_idx"] < 0) | (manifest["item_idx"] >= n)).any():
        raise ValueError(f"image_manifest.parquet: item_idx outside [0, {n})")
    bad = manifest[asin[manifest["item_idx"].to_numpy()] != manifest["parent_asin"].to_numpy()]
    if len(bad):
        raise ValueError(f"image_manifest.parquet: {len(bad)} rows disagree with items.parquet")
    if len(manifest) < n:
        msg = f"image manifest covers {len(manifest)} of {n} items (unfinished image crawl?)"
        if not allow_partial_manifest:
            raise ValueError(f"{msg}; set image.allow_partial_manifest=true to mask the rest")
        log.warning("%s; the rest have no image", msg)
    paths: list[Path | None] = [None] * n
    for i in manifest.loc[manifest["ok"].astype(bool), "item_idx"].to_numpy():
        paths[int(i)] = images_dir / f"{asin[int(i)]}.jpg"
    return paths


def run(cfg: DictConfig, encoder: Encoder) -> dict:
    """Run both passes with `encoder`, write `features/*` and return the meta dict."""
    data_dir = Path(cfg.data_dir)
    items = pd.read_parquet(
        data_dir / "processed" / "items.parquet", columns=["item_idx", "parent_asin", "text"]
    )
    manifest = pd.read_parquet(data_dir / "processed" / "image_manifest.parquet")
    n = len(items)
    texts = items["text"].tolist()
    if any(not t for t in texts):
        raise ValueError("items.parquet: empty text for some item (text is the trunk modality)")
    paths = resolve_image_paths(
        items, manifest, data_dir / "images", bool(cfg.image.allow_partial_manifest)
    )

    # text pass first, then vision pass; the encoder swaps towers on the GPU in between
    text_emb = extract_text_embeddings(encoder, texts, cfg.text.batch_size)
    lengths = np.concatenate(
        [encoder.text_token_lengths(texts[s : s + 4096]) for s in range(0, n, 4096)]
    )
    truncated = float((lengths > encoder.max_text_length).mean())
    image_emb, mask = extract_image_embeddings(
        encoder, paths, cfg.image.batch_size, cfg.image.num_workers
    )

    n_with_path = sum(p is not None for p in paths)
    n_failures = n_with_path - int(mask.sum())
    if n_failures:
        log.warning(
            "%d of %d listed images could not be decoded; masked out", n_failures, n_with_path
        )

    present = np.linalg.norm(image_emb[mask], axis=1)
    if not np.allclose(np.linalg.norm(text_emb, axis=1), 1.0, atol=1e-3) or not np.allclose(
        present, 1.0, atol=1e-3
    ):
        raise ValueError("embeddings are not L2-normalized")

    feat = data_dir / "features"
    feat.mkdir(parents=True, exist_ok=True)
    np.save(feat / "text_emb.npy", text_emb)
    np.save(feat / "image_emb.npy", image_emb)
    np.save(feat / "image_mask.npy", mask)
    meta = {
        "model_id": str(cfg.model.name),
        "dim": int(encoder.dim),
        "n_items": n,
        "n_images": int(mask.sum()),
        "n_image_failures": n_failures,
        "max_text_len": int(encoder.max_text_length),
        "dtype": "float32",
        "text_truncated_fraction": truncated,
        "config": config_to_dict(cfg),
    }
    save_json(meta, feat / "meta.json")
    log.info("wrote %s (n_items=%d, n_images=%d)", feat, n, meta["n_images"])
    return meta


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config(argv, description="Extract SigLIP2 text/image embeddings")
    seed_everything(cfg.seed)
    device = get_device(cfg.device)
    encoder = Siglip2Encoder(
        cfg.model.name, device, half=bool(cfg.model.half), max_text_length=int(cfg.text.max_length)
    )
    run(cfg, encoder)


if __name__ == "__main__":
    main()
