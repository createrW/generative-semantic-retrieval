"""features.extract on the synthetic fixture with a deterministic fake encoder."""

from __future__ import annotations

import shutil
import zlib

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from PIL import Image

from genrec.common.io import load_json
from genrec.features import extract

DIM = 8
N_COLOURED = 6
COLOURS = [(30 * (i + 1), 200 - 25 * i, 40 * i + 10) for i in range(N_COLOURED)]


class FakeEncoder:
    """Text -> hash-seeded vector; image -> function of its mean colour (order-checkable)."""

    dim = DIM
    max_text_length = 16

    @staticmethod
    def _unit(x: np.ndarray) -> np.ndarray:
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)

    def encode_text(self, texts):
        rows = [np.random.default_rng(zlib.crc32(t.encode())).normal(size=DIM) for t in texts]
        return self._unit(np.stack(rows))

    def encode_images(self, images):
        rows = []
        for im in images:
            r, g, b = np.asarray(im.convert("RGB"), dtype=np.float64).reshape(-1, 3).mean(axis=0)
            rows.append([r + 1, g + 1, b + 1, 1.0] + [0.5] * (DIM - 4))
        return self._unit(np.asarray(rows))

    def text_token_lengths(self, texts):
        return np.asarray([len(t.split()) for t in texts], dtype=np.int64)


def expected_image_vec(colour):
    return FakeEncoder._unit(np.asarray([[*(c + 1 for c in colour), 1.0] + [0.5] * (DIM - 4)]))[0]


@pytest.fixture()
def workdir(synthetic_data_dir, tmp_path):
    """Copy of processed/ + hand-made images: 6 good, 1 corrupt, 1 listed-but-missing."""
    shutil.copytree(synthetic_data_dir / "processed", tmp_path / "processed")
    items = pd.read_parquet(tmp_path / "processed" / "items.parquet")
    n = len(items)
    asin = items["parent_asin"].tolist()
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    good = list(range(2, 2 + 2 * N_COLOURED, 2))  # items 2,4,...,12
    for pos, i in enumerate(good):
        Image.new("RGB", (32, 24), COLOURS[pos]).save(img_dir / f"{asin[i]}.jpg", quality=95)
    corrupt, missing = 15, 17
    (img_dir / f"{asin[corrupt]}.jpg").write_bytes(b"this is not a jpeg")
    ok = np.zeros(n, dtype=bool)
    ok[good + [corrupt, missing]] = True
    manifest = pd.DataFrame(
        {
            "item_idx": np.arange(n, dtype=np.int32),
            "parent_asin": asin,
            "ok": ok,
            "width": np.where(ok, 32, 0).astype(np.int32),
            "height": np.where(ok, 24, 0).astype(np.int32),
            "error": "",
        }
    )
    manifest.to_parquet(tmp_path / "processed" / "image_manifest.parquet")
    return tmp_path, good, corrupt, missing


def make_cfg(data_dir, num_workers, allow_partial=False):
    return OmegaConf.create(
        {
            "seed": 0,
            "data_dir": str(data_dir),
            "output_dir": str(data_dir / "out"),
            "device": "cpu",
            "model": {"name": "fake", "half": False},
            "text": {"max_length": 16, "batch_size": 7},
            "image": {
                "batch_size": 3,
                "num_workers": num_workers,
                "allow_partial_manifest": allow_partial,
            },
        }
    )


@pytest.mark.parametrize("num_workers", [0, 3])
def test_outputs_follow_contract_and_row_order(workdir, num_workers):
    data_dir, good, corrupt, missing = workdir
    meta = extract.run(make_cfg(data_dir, num_workers), FakeEncoder())

    n = len(pd.read_parquet(data_dir / "processed" / "items.parquet"))
    feat = data_dir / "features"
    text = np.load(feat / "text_emb.npy")
    image = np.load(feat / "image_emb.npy")
    mask = np.load(feat / "image_mask.npy")
    assert text.shape == image.shape == (n, DIM)
    assert text.dtype == image.dtype == np.float32
    assert mask.shape == (n,) and mask.dtype == np.bool_
    np.testing.assert_allclose(np.linalg.norm(text, axis=1), 1.0, atol=1e-5)

    assert sorted(np.flatnonzero(mask).tolist()) == good
    assert meta["n_images"] == int(mask.sum()) == len(good)
    assert meta["n_image_failures"] == 2  # corrupt + missing file
    assert not mask[corrupt] and not mask[missing]
    assert (image[~mask] == 0).all()
    np.testing.assert_allclose(np.linalg.norm(image[mask], axis=1), 1.0, atol=1e-5)

    # row i describes item i, regardless of worker scheduling
    for pos, i in enumerate(good):
        np.testing.assert_allclose(image[i], expected_image_vec(COLOURS[pos]), atol=0.05)
    texts = pd.read_parquet(data_dir / "processed" / "items.parquet")["text"].tolist()
    for i in (0, 5, n - 1):
        np.testing.assert_allclose(text[i], FakeEncoder().encode_text([texts[i]])[0], atol=1e-6)

    saved = load_json(feat / "meta.json")
    for key in (
        "model_id", "dim", "n_items", "n_images", "n_image_failures",
        "max_text_len", "dtype", "text_truncated_fraction",
    ):  # fmt: skip
        assert key in saved
    assert saved["dim"] == DIM and saved["n_items"] == n and saved["dtype"] == "float32"
    expected_trunc = np.mean([len(t.split()) > 16 for t in texts])
    assert saved["text_truncated_fraction"] == pytest.approx(expected_trunc)


def test_partial_manifest_raises_unless_allowed(workdir):
    data_dir, good, _, _ = workdir
    path = data_dir / "processed" / "image_manifest.parquet"
    pd.read_parquet(path).iloc[:10].to_parquet(path)  # crawl covers items 0..9 only
    with pytest.raises(ValueError, match="allow_partial_manifest"):
        extract.run(make_cfg(data_dir, 0), FakeEncoder())
    assert not (data_dir / "features").exists()  # nothing written on failure
    meta = extract.run(make_cfg(data_dir, 0, allow_partial=True), FakeEncoder())
    assert meta["n_images"] == len([i for i in good if i < 10])
    assert meta["n_image_failures"] == 0


def test_manifest_disagreeing_with_items_raises(workdir):
    data_dir, *_ = workdir
    path = data_dir / "processed" / "image_manifest.parquet"
    m = pd.read_parquet(path)
    m.loc[3, "parent_asin"] = "WRONG"
    m.to_parquet(path)
    with pytest.raises(ValueError, match="disagree"):
        extract.run(make_cfg(data_dir, 0), FakeEncoder())


def test_encoder_with_wrong_shape_is_rejected(workdir):
    class Bad(FakeEncoder):
        def encode_text(self, texts):
            return np.zeros((len(texts), DIM + 1), dtype=np.float32)

    data_dir, *_ = workdir
    with pytest.raises(ValueError, match="encode_text"):
        extract.run(make_cfg(data_dir, 0), Bad())


def test_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as e:
        extract.main(["--help"])
    assert e.value.code == 0
    assert "--config" in capsys.readouterr().out
