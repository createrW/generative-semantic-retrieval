import asyncio
import threading
import time

import pytest

from genrec.serve.batcher import MicroBatcher, QueueFullError
from genrec.serve.engine import FakeEngine

N_ITEMS = 40


def make(engine=None, max_batch_size=4, max_wait_ms=50, max_queue=64):
    engine = engine or FakeEngine(N_ITEMS)
    return MicroBatcher(engine, max_batch_size, max_wait_ms, max_queue), engine


async def test_concurrent_requests_are_batched_within_the_cap():
    batcher, engine = make(max_batch_size=4)
    await batcher.start()
    try:
        results = await asyncio.gather(*(batcher.submit([i, i + 1], 5) for i in range(10)))
    finally:
        await batcher.stop()
    assert all(len(r) == 5 and len({c[0] for c in r}) == 5 for r in results)
    sizes = [s for s, _ in engine.calls]
    assert sum(sizes) == 10 and max(sizes) <= 4 and len(sizes) < 10
    assert batcher.stats["max_batch_seen"] == max(sizes) and batcher.n_requests == 10


async def test_single_request_waits_about_max_wait():
    batcher, engine = make(max_batch_size=8, max_wait_ms=60)
    await batcher.start()
    try:
        t0 = time.perf_counter()
        await batcher.submit([1], 3)
        elapsed = time.perf_counter() - t0
    finally:
        await batcher.stop()
    assert 0.05 <= elapsed < 0.5
    assert engine.calls == [(1, 3)]


async def test_full_batch_is_dispatched_without_waiting():
    batcher, engine = make(max_batch_size=3, max_wait_ms=2000)
    await batcher.start()
    try:
        t0 = time.perf_counter()
        await asyncio.gather(*(batcher.submit([i], 2) for i in range(3)))
        elapsed = time.perf_counter() - t0
    finally:
        await batcher.stop()
    assert elapsed < 1.0 and engine.calls == [(3, 2)]


async def test_mixed_k_generates_batch_max_and_truncates():
    batcher, engine = make(max_batch_size=8)
    await batcher.start()
    try:
        small, large = await asyncio.gather(batcher.submit([1], 3), batcher.submit([2], 7))
    finally:
        await batcher.stop()
    assert engine.calls == [(2, 7)]
    assert len(small) == 3 and len(large) == 7


async def test_exclude_drops_items_then_truncates_to_k():
    batcher, engine = make()
    await batcher.start()
    try:
        plain = await batcher.submit([1], 10)
        banned = frozenset(i for i, _ in plain[:3])
        got = await batcher.submit([1], 5, banned, beams=10)
    finally:
        await batcher.stop()
    assert [c[0] for c in got] == [i for i, _ in plain if i not in banned][:5]


async def test_full_queue_raises_queue_full():
    slow = FakeEngine(N_ITEMS, delay_s=0.3)
    batcher, _ = make(slow, max_batch_size=1, max_wait_ms=0, max_queue=1)
    await batcher.start()
    try:
        first = asyncio.create_task(batcher.submit([1], 2))
        await asyncio.sleep(0.05)  # worker took it and is inside the slow engine call
        second = asyncio.create_task(batcher.submit([2], 2))  # fills the queue
        await asyncio.sleep(0.01)
        with pytest.raises(QueueFullError):
            await batcher.submit([3], 2)
        assert len(await first) == 2 and len(await second) == 2
    finally:
        await batcher.stop()


async def test_engine_failure_fails_the_batch_only():
    engine = FakeEngine(N_ITEMS, fail_with=RuntimeError("boom"))
    batcher, _ = make(engine)
    await batcher.start()
    try:
        with pytest.raises(RuntimeError, match="boom"):
            await batcher.submit([1], 2)
        engine.fail_with = None
        assert len(await batcher.submit([1], 2)) == 2  # batcher keeps serving
    finally:
        await batcher.stop()


async def test_cancelled_request_is_skipped():
    batcher, engine = make(max_wait_ms=100)
    await batcher.start()
    try:
        gone = asyncio.create_task(batcher.submit([1], 2))
        await asyncio.sleep(0.01)
        gone.cancel()
        kept = await batcher.submit([2], 2)
    finally:
        await batcher.stop()
    assert len(kept) == 2 and engine.calls == [(1, 2)]


async def test_engine_runs_off_the_event_loop_thread():
    seen = []

    class Spy(FakeEngine):
        def recall_batch(self, histories, k):
            seen.append(threading.current_thread())
            return super().recall_batch(histories, k)

    batcher, _ = make(Spy(N_ITEMS))
    await batcher.start()
    try:
        await batcher.submit([1], 2)
        thread = await batcher.run_exclusive(threading.current_thread)
    finally:
        await batcher.stop()
    assert seen[0] is not threading.main_thread()
    assert seen[0] is thread  # run_exclusive uses the same single inference thread


async def test_event_loop_stays_responsive_during_inference():
    batcher, _ = make(FakeEngine(N_ITEMS, delay_s=0.3), max_wait_ms=0)
    await batcher.start()
    try:
        job = asyncio.create_task(batcher.submit([1], 2))
        ticks = 0
        while not job.done():
            await asyncio.sleep(0.01)
            ticks += 1
        assert ticks >= 10  # a blocked loop would have ticked ~once
    finally:
        await batcher.stop()


async def test_stop_fails_pending_requests_and_submit_requires_start():
    batcher, _ = make(FakeEngine(N_ITEMS, delay_s=0.2), max_batch_size=1, max_wait_ms=0)
    with pytest.raises(RuntimeError, match="not started"):
        await batcher.submit([1], 2)
    await batcher.start()
    running = asyncio.create_task(batcher.submit([1], 2))
    await asyncio.sleep(0.05)
    waiting = asyncio.create_task(batcher.submit([2], 2))
    await asyncio.sleep(0.01)
    await batcher.stop()
    for t in (running, waiting):
        with pytest.raises(RuntimeError, match="stopped"):
            await t


def test_limits_are_validated():
    with pytest.raises(ValueError):
        MicroBatcher(FakeEngine(3), 0, 1, 1)


async def test_engine_failure_fails_every_request_of_the_batch():
    engine = FakeEngine(N_ITEMS, fail_with=RuntimeError("boom"))
    batcher, _ = make(engine, max_batch_size=8, max_wait_ms=30)
    await batcher.start()
    try:
        results = await asyncio.gather(
            *(batcher.submit([i], 2) for i in range(3)), return_exceptions=True
        )
        engine.fail_with = None
        assert len(await batcher.submit([1], 2)) == 2
    finally:
        await batcher.stop()
    assert engine.calls[0][0] == 3  # one batch of three ...
    assert all(isinstance(r, RuntimeError) and "boom" in str(r) for r in results)  # ... all failed


async def test_stop_while_a_batch_is_being_collected_fails_its_requests():
    batcher, engine = make(max_batch_size=8, max_wait_ms=5000)
    await batcher.start()
    waiting = [asyncio.create_task(batcher.submit([i], 2)) for i in range(2)]
    await asyncio.sleep(0.05)  # both are held by the collector, which waits for more
    await batcher.stop()
    for t in waiting:
        with pytest.raises(RuntimeError, match="stopped"):
            await asyncio.wait_for(t, 1.0)
    assert engine.calls == []


async def test_wait_window_starts_at_enqueue_time_not_at_dequeue_time():
    starts = []

    class Slow(FakeEngine):
        def recall_batch(self, histories, k):
            starts.append(time.monotonic())
            return super().recall_batch(histories, k)

    batcher, _ = make(Slow(N_ITEMS, delay_s=0.2), max_batch_size=8, max_wait_ms=150)
    await batcher.start()
    try:
        first = asyncio.create_task(batcher.submit([1], 2))
        await asyncio.sleep(0.2)  # first batch is running (started at ~0.15 s, ends at ~0.35 s)
        second = asyncio.create_task(batcher.submit([2], 2))
        await asyncio.gather(first, second)
    finally:
        await batcher.stop()
    # second was enqueued at 0.2 s, its 150 ms window ended at 0.35 s = when the first batch
    # finished: it must start right away, not wait another 150 ms
    assert starts[1] - (starts[0] + 0.2) < 0.08
