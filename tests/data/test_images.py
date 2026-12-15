"""Image downloader tests against a local aiohttp server (offline)."""

from __future__ import annotations

import io
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from omegaconf import OmegaConf
from PIL import Image

from genrec.data import images as im


def _png(size=(900, 300), mode="RGBA") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, (200, 30, 30, 128) if mode == "RGBA" else 90).save(buf, format="PNG")
    return buf.getvalue()


def _icfg(**kw):
    base = {
        "max_side": 448,
        "jpeg_quality": 90,
        "concurrency": 4,
        "timeout_s": 5,
        "retries": 2,
        "backoff_s": 0.01,
        "user_agent": "test-agent",
    }
    return OmegaConf.create({**base, **kw})


@pytest.fixture
async def server():
    hits: Counter[str] = Counter()
    agents: list[str] = []

    async def handle(request: web.Request) -> web.Response:
        name = request.match_info["name"]
        hits[name] += 1
        agents.append(request.headers.get("User-Agent", ""))
        if name == "ok.png":
            return web.Response(body=_png(), content_type="image/png")
        if name == "gray.png":
            return web.Response(body=_png((50, 40), "L"), content_type="image/png")
        if name == "corrupt.jpg":
            return web.Response(body=b"this is not an image", content_type="image/jpeg")
        if name == "missing.jpg":
            return web.Response(status=404)
        if name == "flaky.png":
            if hits[name] < 3:
                return web.Response(status=503)
            return web.Response(body=_png((40, 40), "RGB"), content_type="image/png")
        if name == "always503.png":
            return web.Response(status=503)
        return web.Response(status=500)

    app = web.Application()
    app.router.add_get("/{name}", handle)
    srv = TestServer(app)
    await srv.start_server()
    srv.hits = hits  # type: ignore[attr-defined]
    srv.agents = agents  # type: ignore[attr-defined]
    yield srv
    await srv.close()


def _items(server: TestServer, names: list[str | None]):
    return [
        (i, f"ASIN{i}", None if n is None else str(server.make_url(f"/{n}")))
        for i, n in enumerate(names)
    ]


async def test_success_error_corrupt_and_missing_url(server, tmp_path: Path):
    names = ["ok.png", "gray.png", "missing.jpg", "corrupt.jpg", None, "flaky.png", "always503.png"]
    rows = await im.download_images(_items(server, names), tmp_path / "img", _icfg())
    by = {r["parent_asin"]: r for r in rows}

    ok = by["ASIN0"]
    assert ok["ok"] and (ok["width"], ok["height"]) == (448, 149) and ok["error"] == ""
    with Image.open(tmp_path / "img" / "ASIN0.jpg") as saved:
        assert saved.format == "JPEG" and saved.mode == "RGB" and saved.size == (448, 149)
    with Image.open(tmp_path / "img" / "ASIN1.jpg") as gray:  # small grayscale: RGB, not upscaled
        assert gray.mode == "RGB" and gray.size == (50, 40)

    assert not by["ASIN2"]["ok"] and by["ASIN2"]["error"] == "http_404"
    assert server.hits["missing.jpg"] == 1  # 404 is not retried
    assert not by["ASIN3"]["ok"] and by["ASIN3"]["error"].startswith("decode_error")
    assert not (tmp_path / "img" / "ASIN3.jpg").exists()
    assert not by["ASIN4"]["ok"] and by["ASIN4"]["error"] == "no_image_url"
    assert by["ASIN5"]["ok"] and server.hits["flaky.png"] == 3  # 2 x 503 then success
    assert not by["ASIN6"]["ok"] and by["ASIN6"]["error"] == "http_503"
    assert server.hits["always503.png"] == 3  # 1 try + 2 retries
    assert set(server.agents) == {"test-agent"}
    assert [r["item_idx"] for r in rows] == list(range(len(names)))  # input order kept
    assert not list((tmp_path / "img").glob("*.part"))


async def test_resume_skips_existing_valid_images(server, tmp_path: Path):
    items = _items(server, ["ok.png", "missing.jpg"])
    first = await im.download_images(items, tmp_path / "img", _icfg())
    assert first[0]["ok"] and not first[1]["ok"]
    server.hits.clear()

    second = await im.download_images(items, tmp_path / "img", _icfg())
    assert second[0] == first[0]  # same width/height read back from the file
    assert server.hits["ok.png"] == 0  # not requested again
    assert server.hits["missing.jpg"] == 1  # failures are retried on the next run


async def test_corrupt_existing_file_is_redownloaded(server, tmp_path: Path):
    (tmp_path / "img").mkdir()
    (tmp_path / "img" / "ASIN0.jpg").write_bytes(b"garbage")
    rows = await im.download_images(_items(server, ["ok.png"]), tmp_path / "img", _icfg())
    assert rows[0]["ok"] and server.hits["ok.png"] == 1


async def test_connection_error_is_recorded_not_raised(tmp_path: Path):
    rows = await im.download_images(
        [(0, "A0", "http://127.0.0.1:9/nope.jpg")], tmp_path / "img", _icfg(retries=1)
    )
    assert not rows[0]["ok"] and "Error" in rows[0]["error"]


async def test_unsafe_asin_is_rejected_without_request(server, tmp_path: Path):
    items = [(0, "../evil", str(server.make_url("/ok.png")))]
    rows = await im.download_images(items, tmp_path / "img", _icfg())
    assert not rows[0]["ok"] and rows[0]["error"] == "unsafe_asin"
    assert server.hits["ok.png"] == 0 and not (tmp_path / "evil.jpg").exists()


def test_manifest_frame_dtypes_and_select_items():
    df = im.manifest_frame([im._row(3, "A", True, 10, 20), im._row(4, "B", False, error="x")])
    assert list(df.columns) == list(im.MANIFEST_COLUMNS)
    assert str(df["item_idx"].dtype) == "int32" and df["ok"].dtype == bool
    items = pd.DataFrame(
        {
            "item_idx": range(10),
            "parent_asin": [f"A{i}" for i in range(10)],
            "image_url": [None if i % 3 == 0 else f"u{i}" for i in range(10)],
        }
    )
    assert len(im.select_items(items, None, 0)) == 10
    a, b = im.select_items(items, 4, 7), im.select_items(items, 4, 7)
    assert list(a["item_idx"]) == list(b["item_idx"]) and len(a) == 4
    assert a["image_url"].notna().all()
    with pytest.raises(ValueError, match="exceeds"):
        im.select_items(items, 8, 0)


async def test_run_images_writes_manifest(server, tmp_path: Path):
    import asyncio

    proc = tmp_path / "processed"
    proc.mkdir()
    urls = [str(server.make_url("/ok.png")), None, str(server.make_url("/missing.jpg"))]
    pd.DataFrame(
        {"item_idx": [0, 1, 2], "parent_asin": ["A0", "A1", "A2"], "image_url": urls}
    ).to_parquet(proc / "items.parquet")
    cfg = OmegaConf.create(
        {"seed": 0, "data_dir": str(tmp_path), "output_dir": "o", "images": _icfg(limit=None)}
    )
    summary = await asyncio.to_thread(im.run_images, cfg)
    assert summary["n_ok"] == 1 and summary["n_failed"] == 2
    manifest = pd.read_parquet(proc / "image_manifest.parquet")
    assert manifest["ok"].tolist() == [True, False, False]
    assert manifest["error"].tolist() == ["", "no_image_url", "http_404"]
    schema = pq.read_schema(proc / "image_manifest.parquet")
    assert [str(f.type) for f in schema] == ["int32", "string", "bool", "int32", "int32", "string"]
    assert (tmp_path / "images" / "A0.jpg").is_file()


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as exc:
        im.main(["--help"])
    assert exc.value.code == 0
    assert "--config" in capsys.readouterr().out
