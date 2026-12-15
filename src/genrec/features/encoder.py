"""SigLIP2 dual encoder: the only module in `features` that touches `transformers`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from genrec.common.logging import get_logger

log = get_logger(__name__)


class Encoder(Protocol):
    """Anything that maps texts / PIL images to L2-normalized float32 vectors of width `dim`."""

    dim: int
    max_text_length: int

    def encode_text(self, texts: list[str]) -> np.ndarray:
        """texts -> [B, D] float32, rows L2-normalized."""

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        """RGB PIL images -> [B, D] float32, rows L2-normalized."""

    def text_token_lengths(self, texts: Sequence[str]) -> np.ndarray:
        """Un-truncated token count of each text -> [B] int64."""


def _unit_rows(x: torch.Tensor) -> np.ndarray:
    """[B, D] any float dtype -> float32 numpy with L2-normalized rows (normalized in fp32)."""
    return F.normalize(x.float(), dim=-1).cpu().numpy().astype(np.float32, copy=False)


class Siglip2Encoder:
    """SigLIP2 (fixed-resolution `SiglipModel` checkpoints) text + image encoder.

    The model stays on the CPU; only the tower being used is moved to `device`, and the other
    tower is moved back (followed by `torch.cuda.empty_cache()`), so peak GPU memory is one tower.
    Half precision is used only when `device` is CUDA.
    """

    def __init__(
        self,
        model_name: str,
        device: torch.device,
        half: bool = True,
        max_text_length: int = 64,
    ) -> None:
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        self.device = device
        self.max_text_length = max_text_length
        self.dtype = torch.float16 if (half and device.type == "cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.image_processor = AutoImageProcessor.from_pretrained(model_name)
        # no trust_remote_code: SigLIP2 is a native transformers architecture
        self.model = AutoModel.from_pretrained(model_name, dtype=self.dtype).eval()
        self.dim = int(self.model.config.text_config.projection_size)
        vision_dim = int(self.model.config.vision_config.hidden_size)
        if vision_dim != self.dim:
            raise ValueError(f"{model_name}: text dim {self.dim} != vision dim {vision_dim}")
        self._active: str | None = None
        log.info(
            "loaded %s (dim=%d, dtype=%s, device=%s)", model_name, self.dim, self.dtype, device
        )

    def _activate(self, tower: str) -> None:
        """Make `tower` ('text' | 'vision') the only one resident on the device."""
        if self._active == tower:
            return
        other = "vision" if tower == "text" else "text"
        getattr(self.model, f"{other}_model").to("cpu")
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        getattr(self.model, f"{tower}_model").to(self.device)
        self._active = tower

    def _tokenize(self, texts: Sequence[str], **kwargs) -> dict[str, torch.Tensor]:
        # this tokenizer class does not lower-case, SigLIP2 was trained on lower-cased text
        return self.tokenizer([t.lower() for t in texts], return_tensors="pt", **kwargs)

    def text_token_lengths(self, texts: Sequence[str]) -> np.ndarray:
        """Un-truncated token counts (including the EOS token) -> [B] int64."""
        ids = self.tokenizer([t.lower() for t in texts], truncation=False)["input_ids"]
        return np.asarray([len(x) for x in ids], dtype=np.int64)

    @torch.inference_mode()
    def encode_text(self, texts: list[str]) -> np.ndarray:
        """texts -> [B, D] float32, L2-normalized. Fixed padding to max_length is mandatory:
        the pooled output is the last position's hidden state."""
        self._activate("text")
        enc = self._tokenize(
            texts, padding="max_length", max_length=self.max_text_length, truncation=True
        )
        out = self.model.get_text_features(input_ids=enc["input_ids"].to(self.device))
        return _unit_rows(out.pooler_output)

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        """RGB PIL images -> [B, D] float32, L2-normalized."""
        self._activate("vision")
        px = self.image_processor(images=images, return_tensors="pt")["pixel_values"]
        out = self.model.get_image_features(pixel_values=px.to(self.device, self.dtype))
        return _unit_rows(out.pooler_output)
