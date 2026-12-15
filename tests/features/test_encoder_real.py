"""Real SigLIP2 checkpoint on CPU with tiny inputs. Needs the cached/downloadable so400m."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

pytestmark = [pytest.mark.network, pytest.mark.slow]

CONFIG = "configs/features.yaml"


def test_real_siglip2_matches_caption():
    from genrec.features.encoder import Siglip2Encoder

    name = OmegaConf.load(CONFIG).model.name
    enc = Siglip2Encoder(name, torch.device("cpu"), half=True, max_text_length=64)
    assert enc.dtype == torch.float32  # half precision only on CUDA

    t = enc.encode_text(["a photo of a red square", "a photo of a cat"])
    assert t.shape == (2, enc.dim) and t.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(t, axis=1), 1.0, atol=1e-4)

    img = Image.new("RGB", (224, 224), "white")
    ImageDraw.Draw(img).rectangle([56, 56, 168, 168], fill=(255, 0, 0))
    v = enc.encode_images([img])
    assert v.shape == (1, enc.dim) and v.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)

    sims = v @ t.T
    assert sims[0, 0] > sims[0, 1], f"matching caption must win, got {sims}"

    # text longer than the 64-token window is counted as truncated
    lengths = enc.text_token_lengths(["short", "word " * 200])
    assert lengths[0] < 64 < lengths[1]
