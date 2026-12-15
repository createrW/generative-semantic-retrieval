"""Residual-quantization VAE (TIGER / LC-Rec style) with k-means init and dead-code re-seeding."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


def _sq_dist(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Squared L2 distances. x [n, d], c [k, d] -> [n, k] (clamped at 0)."""
    d2 = (x * x).sum(1, keepdim=True) - 2.0 * (x @ c.T) + (c * c).sum(1)[None, :]
    return d2.clamp_min(0.0)


def _randint(high: int, size: tuple[int, ...], like: torch.Tensor, g: torch.Generator | None):
    dev = g.device if g is not None else like.device
    return torch.randint(0, high, size, generator=g, device=dev).to(like.device)


def _randn(shape: tuple[int, ...], like: torch.Tensor, g: torch.Generator | None):
    dev = g.device if g is not None else like.device
    return torch.randn(shape, generator=g, device=dev, dtype=like.dtype).to(like.device)


def kmeans(
    x: torch.Tensor, k: int, iters: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """k-means with k-means++ seeding. x [n, d] -> centroids [k, d].

    Empty clusters are re-seeded from the points farthest from their centroid. If n < k the
    centroids are points sampled with replacement plus small noise.
    """
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"x must have shape [n, d] with n > 0, got {tuple(x.shape)}")
    n, d = x.shape
    if n < k:
        idx = _randint(n, (k,), x, generator)
        scale = x.std(correction=0).clamp_min(1e-6) * 1e-2
        return x[idx] + _randn((k, d), x, generator) * scale

    # k-means++ seeding.
    centroids = torch.empty(k, d, dtype=x.dtype, device=x.device)
    centroids[0] = x[_randint(n, (1,), x, generator)[0]]
    min_d2 = _sq_dist(x, centroids[:1]).squeeze(1)
    for i in range(1, k):
        total = min_d2.sum()
        if total.item() <= 0.0:
            pick = _randint(n, (1,), x, generator)[0]
        else:
            dev = generator.device if generator is not None else x.device
            pick = torch.multinomial(min_d2.to(dev), 1, generator=generator).to(x.device)[0]
        centroids[i] = x[pick]
        min_d2 = torch.minimum(min_d2, _sq_dist(x, centroids[i : i + 1]).squeeze(1))

    prev = None
    for _ in range(iters):
        d2 = _sq_dist(x, centroids)
        assign = d2.argmin(1)
        if prev is not None and torch.equal(assign, prev):
            break
        prev = assign
        sums = torch.zeros_like(centroids).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k)
        nonempty = counts > 0
        centroids[nonempty] = sums[nonempty] / counts[nonempty, None].to(x.dtype)
        n_empty = int((~nonempty).sum())
        if n_empty:
            own = d2.gather(1, assign[:, None]).squeeze(1)
            far = own.topk(n_empty).indices
            centroids[~nonempty] = x[far]
            prev = None
    return centroids


class ResidualQuantizer(nn.Module):
    """`num_levels` residual codebooks of `codebook_size` codes in a `dim`-d latent."""

    def __init__(self, dim: int, num_levels: int, codebook_size: int) -> None:
        super().__init__()
        self.codebooks = nn.Parameter(torch.randn(num_levels, codebook_size, dim) * 0.1)

    @property
    def num_levels(self) -> int:
        return self.codebooks.shape[0]

    @property
    def codebook_size(self) -> int:
        return self.codebooks.shape[1]

    @staticmethod
    def _nearest(r: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
        return _sq_dist(r, codebook).argmin(1)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """z [B, d] -> {"z_q" [B, d] (straight-through), "codes" [B, L], "codebook_loss",
        "commit_loss"} (the two losses are means over levels)."""
        residual = z
        z_q = torch.zeros_like(z)
        codes = []
        codebook_loss = z.new_zeros(())
        commit_loss = z.new_zeros(())
        for level in range(self.num_levels):
            book = self.codebooks[level]
            idx = self._nearest(residual.detach(), book.detach())
            e = book[idx]
            codebook_loss = codebook_loss + F.mse_loss(e, residual.detach())
            commit_loss = commit_loss + F.mse_loss(e.detach(), residual)
            residual = residual - e.detach()
            z_q = z_q + e
            codes.append(idx)
        return {
            "z_q": z + (z_q - z).detach(),
            "codes": torch.stack(codes, dim=1),
            "codebook_loss": codebook_loss / self.num_levels,
            "commit_loss": commit_loss / self.num_levels,
        }

    @torch.no_grad()
    def encode(self, z: torch.Tensor) -> torch.Tensor:
        """z [B, d] -> codes [B, L] long."""
        residual = z
        codes = []
        for level in range(self.num_levels):
            idx = self._nearest(residual, self.codebooks[level])
            residual = residual - self.codebooks[level][idx]
            codes.append(idx)
        return torch.stack(codes, dim=1)

    @torch.no_grad()
    def residual_before_level(self, z: torch.Tensor, level: int) -> torch.Tensor:
        """Residual entering `level` (0-based) after the nearest codewords of levels < level."""
        if not 0 <= level < self.num_levels:
            raise ValueError(f"level {level} outside [0, {self.num_levels})")
        residual = z
        for lv in range(level):
            idx = self._nearest(residual, self.codebooks[lv])
            residual = residual - self.codebooks[lv][idx]
        return residual


def _mlp(dims: Sequence[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class RQVAE(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int],
        latent_dim: int,
        num_levels: int,
        codebook_size: int,
        beta: float,
    ) -> None:
        super().__init__()
        dims = [in_dim, *hidden_dims, latent_dim]
        self.encoder = _mlp(dims)
        self.decoder = _mlp(dims[::-1])
        self.quantizer = ResidualQuantizer(latent_dim, num_levels, codebook_size)
        self.beta = float(beta)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x [B, in_dim] -> recon, loss, recon_loss, codebook_loss, commit_loss, codes [B, L]."""
        z = self.encoder(x)
        q = self.quantizer(z)
        recon = self.decoder(q["z_q"])
        recon_loss = F.mse_loss(recon, x)
        loss = recon_loss + q["codebook_loss"] + self.beta * q["commit_loss"]
        return {
            "recon": recon,
            "loss": loss,
            "recon_loss": recon_loss,
            "codebook_loss": q["codebook_loss"],
            "commit_loss": q["commit_loss"],
            "codes": q["codes"],
        }

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, in_dim] -> codes [B, L] long."""
        return self.quantizer.encode(self.encoder(x))

    @torch.no_grad()
    def last_level_residual(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, in_dim] -> residual [B, d] entering the last level."""
        z = self.encoder(x)
        return self.quantizer.residual_before_level(z, self.quantizer.num_levels - 1)

    @torch.no_grad()
    def init_codebooks(
        self, x_all: torch.Tensor, iters: int, generator: torch.Generator | None = None
    ) -> None:
        """Level-wise k-means on the encoder outputs / residuals of all items."""
        residual = self.encoder(x_all)
        for level in range(self.quantizer.num_levels):
            centroids = kmeans(residual, self.quantizer.codebook_size, iters, generator)
            self.quantizer.codebooks.data[level] = centroids
            idx = _sq_dist(residual, centroids).argmin(1)
            residual = residual - centroids[idx]

    @torch.no_grad()
    def reset_dead_codes(
        self, x_all: torch.Tensor, generator: torch.Generator | None = None
    ) -> int:
        """Re-seed codes unused over `x_all` from residuals of items in the most-used code.

        Returns the number of re-seeded codes (summed over levels).
        """
        residual = self.encoder(x_all)
        total = 0
        for level in range(self.quantizer.num_levels):
            book = self.quantizer.codebooks.data[level]
            idx = _sq_dist(residual, book).argmin(1)
            counts = torch.bincount(idx, minlength=book.shape[0])
            dead = (counts == 0).nonzero().squeeze(1)
            if dead.numel():
                members = (idx == counts.argmax()).nonzero().squeeze(1)
                pick = members[_randint(members.numel(), (dead.numel(),), x_all, generator)]
                noise = _randn((dead.numel(), book.shape[1]), x_all, generator)
                scale = residual.std(correction=0).clamp_min(1e-6) * 1e-2
                book[dead] = residual[pick] + noise * scale
                idx = _sq_dist(residual, book).argmin(1)
                total += int(dead.numel())
            residual = residual - book[idx]
        return total
