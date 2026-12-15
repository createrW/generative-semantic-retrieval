import numpy as np
import pytest

from genrec.sft.sampler import EpochBatchSampler, padding_ratio


def _skewed_lengths(n: int = 20_000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (30 + 4 * np.minimum(rng.geometric(0.25, size=n), 20)).astype(np.int32)


def _ranks(x) -> np.ndarray:
    return np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)


@pytest.mark.parametrize("bucket", [False, True])
@pytest.mark.parametrize("n,b", [(1000, 16), (1001, 16), (7, 16), (16, 16)])
def test_every_index_once_and_length(bucket, n, b):
    s = EpochBatchSampler(_skewed_lengths(n), b, seed=1, bucket=bucket, chunk_batches=5)
    batches = list(s)
    flat = [i for batch in batches for i in batch]
    assert sorted(flat) == list(range(n))
    assert len(s) == len(batches) == -(-n // b)
    assert sum(len(x) < b for x in batches) <= 1  # only one short batch, no drop_last


@pytest.mark.parametrize("bucket", [False, True])
def test_deterministic_per_seed_and_epoch(bucket):
    lengths = _skewed_lengths(2000)
    a = EpochBatchSampler(lengths, 16, seed=7, bucket=bucket)
    b = EpochBatchSampler(lengths, 16, seed=7, bucket=bucket)
    assert a.batches(3) == b.batches(3)
    assert a.batches(3) != a.batches(4)
    assert a.batches(3) != EpochBatchSampler(lengths, 16, seed=8, bucket=bucket).batches(3)
    a.set_epoch(3)
    assert list(a) == b.batches(3)
    assert list(a) == list(a)  # iterating does not advance the epoch


def test_bucketing_cuts_padding_and_keeps_order_random():
    lengths = _skewed_lengths()
    plain = EpochBatchSampler(lengths, 16, seed=0, bucket=False)
    bucket = EpochBatchSampler(lengths, 16, seed=0, bucket=True, chunk_batches=100)
    assert padding_ratio(lengths, plain.batches(0)) >= 1.5
    batches = bucket.batches(0)
    assert padding_ratio(lengths, batches) <= 1.10
    # batch order is random: neither position nor length of the batch tells the other
    mean_len = np.array([lengths[b].mean() for b in batches])
    rho = np.corrcoef(_ranks(np.arange(len(batches))), _ranks(mean_len))[0, 1]
    assert abs(rho) < 0.2
    # batch composition changes with the epoch
    assert batches != bucket.batches(1)


def test_validation():
    with pytest.raises(ValueError):
        EpochBatchSampler([], 4, seed=0)
    with pytest.raises(ValueError):
        EpochBatchSampler([1, 2], 0, seed=0)
    with pytest.raises(ValueError):
        EpochBatchSampler([1, 2], 2, seed=0, chunk_batches=0)


def test_set_epoch_reaches_the_batches_an_accelerate_loader_iterates():
    """After `accelerator.prepare` the loader must iterate the epoch the trainer selected."""
    import torch
    from accelerate import Accelerator
    from torch.utils.data import DataLoader

    lengths = _skewed_lengths(130)
    sampler = EpochBatchSampler(lengths, 8, seed=3, bucket=True, chunk_batches=4)
    data = torch.arange(130)
    loader = DataLoader(data, batch_sampler=sampler, collate_fn=lambda rows: torch.stack(rows))
    loader = Accelerator(cpu=True).prepare(loader)
    for epoch in (2, 0, 1):  # a resumed run starts at epoch 2, not at its own counter 0
        sampler.set_epoch(epoch)
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        got = [b.tolist() for b in loader]
        assert got == sampler.batches(epoch)
    assert sampler.batches(0) != sampler.batches(1)
