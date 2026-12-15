"""Device selection."""

from __future__ import annotations

import torch


def get_device(prefer: str = "auto") -> torch.device:
    """`auto` -> cuda if available else cpu; `cpu`/`cuda` explicit (`cuda` raises without CUDA)."""
    if prefer == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer.split(":")[0] == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"device {prefer!r} requested but CUDA is not available")
        return torch.device(prefer)
    raise ValueError(f"unknown device preference {prefer!r}; use auto, cpu or cuda")
