"""Gated residual fusion of a text trunk and an image branch into one 256-d item vector."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

VARIANTS = ("gated", "gated_noreg", "scalar_gate", "mean", "concat", "text_only", "image_only")
GATE_VARIANTS = ("gated", "gated_noreg", "scalar_gate")


@dataclass
class FusionOutput:
    e: torch.Tensor  # [B, out_dim] fused, L2-normalized
    h_t: torch.Tensor  # [B, out_dim] text projection, L2-normalized
    h_v: torch.Tensor  # [B, out_dim] image projection, L2-normalized (meaningless where mask False)
    gate: torch.Tensor | None  # [B, out_dim] in (0, 1) for gate variants, else None

    def index(self, idx: torch.Tensor) -> FusionOutput:
        """Row selection (used to expand per-unique-item outputs back to pair rows)."""
        return FusionOutput(
            self.e[idx], self.h_t[idx], self.h_v[idx], None if self.gate is None else self.gate[idx]
        )


def _mlp(d_in: int, hidden: int, d_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_out)
    )


class _Projection(nn.Module):
    """P(x) = normalize(W x + MLP(W x)); the MLP's last layer starts at zero (linear map)."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.mlp = _mlp(out_dim, hidden, out_dim, dropout)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.lin(x)
        return F.normalize(z + self.mlp(z), dim=-1)


class GatedFusion(nn.Module):
    """Text trunk + gated image residual: z = h_t + m * g * (h_v - h_t), e = normalize(z).

    Where the image is missing (m = 0) every variant returns the normalized text projection.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 256,
        proj_hidden: int = 512,
        gate_hidden: int = 256,
        dropout: float = 0.1,
        variant: str = "gated",
        gate_init: float = 0.3,
    ) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
        if not 0.0 < gate_init < 1.0:
            raise ValueError(f"gate_init must lie in (0, 1), got {gate_init}")
        self.variant = variant
        self.out_dim = out_dim
        self.proj_t = _Projection(in_dim, out_dim, proj_hidden, dropout)
        self.proj_v = _Projection(in_dim, out_dim, proj_hidden, dropout)
        if variant in GATE_VARIANTS:
            gate_out = 1 if variant == "scalar_gate" else out_dim
            self.gate_mlp = _mlp(4 * out_dim + 1, gate_hidden, gate_out, dropout)
            with torch.no_grad():
                self.gate_mlp[-1].weight.mul_(0.01)
                self.gate_mlp[-1].bias.fill_(math.log(gate_init / (1.0 - gate_init)))
        if variant == "concat":
            self.concat_mlp = _mlp(2 * out_dim, proj_hidden, out_dim, dropout)
            nn.init.zeros_(self.concat_mlp[-1].weight)
            nn.init.zeros_(self.concat_mlp[-1].bias)

    def forward(self, text: torch.Tensor, image: torch.Tensor, mask: torch.Tensor) -> FusionOutput:
        """text, image [B, in_dim]; mask [B] bool (image present)."""
        h_t = self.proj_t(text)
        h_v = self.proj_v(image)
        m = mask.to(h_t.dtype).unsqueeze(-1)
        gate: torch.Tensor | None = None
        if self.variant in GATE_VARIANTS:
            cos = F.cosine_similarity(text, image, dim=-1, eps=1e-8).unsqueeze(-1)
            u = torch.cat([h_t, h_v, h_t * h_v, (h_t - h_v).abs(), cos], dim=-1)
            gate = torch.sigmoid(self.gate_mlp(u)).expand(-1, self.out_dim)
            e = F.normalize(h_t + m * gate * (h_v - h_t), dim=-1)
        elif self.variant == "mean":
            e = F.normalize(h_t + 0.5 * m * (h_v - h_t), dim=-1)
        elif self.variant == "concat":
            e = F.normalize(h_t + m * self.concat_mlp(torch.cat([h_t, h_v], dim=-1)), dim=-1)
        elif self.variant == "text_only":
            e = h_t
        else:  # image_only
            e = torch.where(mask.unsqueeze(-1), h_v, h_t)
        return FusionOutput(e=e, h_t=h_t, h_v=h_v, gate=gate)
