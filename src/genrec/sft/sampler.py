"""Deterministic epoch batch sampler with optional length bucketing.

Random batches of variable-length rows are padded to their longest row. Bucketing sorts rows by
length inside windows of `batch_size * chunk_batches` random indices, cuts every window into
batches and then shuffles the list of batches: batches contain similar lengths (little padding),
yet their composition is random and the batch order carries no length trend.

The output is a pure function of `(lengths, batch_size, seed, bucket, chunk_batches, epoch)`; no
global RNG is touched, so every DDP process and every restarted process builds the same list.
"""

from __future__ import annotations

import math

import numpy as np
from torch.utils.data import Sampler


class EpochBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        lengths,
        batch_size: int,
        *,
        seed: int,
        bucket: bool = False,
        chunk_batches: int = 100,
    ) -> None:
        """lengths: one token count per sample (only used with `bucket=True`)."""
        lengths = np.asarray(lengths)
        if lengths.ndim != 1 or len(lengths) < 1:
            raise ValueError(f"lengths must be a non-empty 1-D array, got shape {lengths.shape}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if chunk_batches < 1:
            raise ValueError(f"chunk_batches must be >= 1, got {chunk_batches}")
        self.lengths = lengths
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.bucket = bool(bucket)
        self.chunk_batches = int(chunk_batches)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def batches(self, epoch: int) -> list[list[int]]:
        """All batches of `epoch`: every index exactly once; only one batch can be short."""
        n, b = len(self.lengths), self.batch_size
        rng = np.random.default_rng([self.seed, int(epoch)])
        perm = rng.permutation(n)
        if not self.bucket:
            return [perm[i : i + b].tolist() for i in range(0, n, b)]
        out: list[list[int]] = []
        window = b * self.chunk_batches
        for start in range(0, n, window):
            chunk = perm[start : start + window]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            out.extend(chunk[i : i + b].tolist() for i in range(0, len(chunk), b))
        # With gradient accumulation one optimizer step sums consecutive micro-batches, which must
        # not all come from the same length bucket.
        order = rng.permutation(len(out))
        return [out[i] for i in order]

    def __iter__(self):
        yield from self.batches(self.epoch)

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def padding_ratio(lengths, batches: list[list[int]]) -> float:
    """Positions processed (every row padded to its batch maximum) / real tokens."""
    lengths = np.asarray(lengths, dtype=np.int64)
    padded = sum(len(b) * int(lengths[b].max()) for b in batches)
    return padded / int(lengths.sum())

