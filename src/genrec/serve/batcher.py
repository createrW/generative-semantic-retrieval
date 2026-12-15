"""Server-side micro-batching (request-level dynamic batching with a bounded wait).

Concurrent `submit` calls are collected until `max_batch_size` requests are queued or
`max_wait_ms` has elapsed since the first one; one `engine.recall_batch` call then serves the
whole batch on a dedicated single-thread executor, so the event loop never blocks on the model
and GPU access is serialized without locks. This is the "delayed batching" of Clipper
(Crankshaw et al., NSDI 2017) and the `max_queue_delay` / `batch_wait_timeout_s` knob of Triton
and Ray Serve. Decoding always takes exactly four steps, so every request of a batch finishes
together and iteration-level (continuous) batching would add nothing.

The bounded queue is fed with `put_nowait`; a full queue raises `QueueFullError` immediately
(HTTP 503 + Retry-After) instead of letting latency grow without limit.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from genrec.common.logging import get_logger
from genrec.serve.engine import RecallEngine

log = get_logger(__name__)


class QueueFullError(RuntimeError):
    """The batcher queue is at capacity."""


@dataclass
class _Request:
    history: list[int]
    k: int  # candidates returned to the caller
    beams: int  # candidates generated for it (>= k when `exclude` is used)
    exclude: frozenset[int] | None
    future: asyncio.Future
    t_enqueued: float = field(default_factory=time.monotonic)


class MicroBatcher:
    def __init__(
        self, engine: RecallEngine, max_batch_size: int, max_wait_ms: float, max_queue: int
    ) -> None:
        if max_batch_size < 1 or max_queue < 1 or max_wait_ms < 0:
            raise ValueError(
                f"bad batcher limits: max_batch_size={max_batch_size}, "
                f"max_wait_ms={max_wait_ms}, max_queue={max_queue}"
            )
        self.engine = engine
        self.max_batch_size = max_batch_size
        self.max_wait_s = max_wait_ms / 1000.0
        self.max_queue = max_queue
        self.n_batches = 0
        self.n_requests = 0
        self.max_batch_seen = 0
        self._queue: asyncio.Queue[_Request] | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._task: asyncio.Task | None = None

    @property
    def stats(self) -> dict[str, int]:
        return {
            "n_batches": self.n_batches,
            "n_requests": self.n_requests,
            "max_batch_seen": self.max_batch_seen,
            "queue_depth": 0 if self._queue is None else self._queue.qsize(),
        }

    async def start(self) -> None:
        if self._task is not None:
            raise RuntimeError("batcher already started")
        self._queue = asyncio.Queue(maxsize=self.max_queue)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recall-engine")
        self._task = asyncio.create_task(self._run(), name="micro-batcher")

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)
        self._task = None
        assert self._queue is not None and self._executor is not None
        while not self._queue.empty():  # fail whatever is still waiting
            self._fail([self._queue.get_nowait()], RuntimeError("batcher stopped"))
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._executor = None
        self._queue = None

    async def submit(
        self,
        history: list[int],
        k: int,
        exclude: frozenset[int] | None = None,
        beams: int | None = None,
    ) -> list[tuple[int, float]]:
        """Enqueue one request and wait for its batch.

        Generates `beams` candidates (default `k`), drops items of `exclude`, returns the first
        `k`. Raises QueueFullError when the bounded queue is full.
        """
        if self._queue is None:
            raise RuntimeError("batcher not started")
        beams = k if beams is None else beams
        if k < 1 or beams < k:
            raise ValueError(f"need 1 <= k <= beams, got k={k}, beams={beams}")
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        try:
            self._queue.put_nowait(_Request(list(history), k, beams, exclude, future))
        except asyncio.QueueFull:
            raise QueueFullError(f"queue full ({self.max_queue})") from None
        return await future

    async def run_exclusive(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Run a blocking callable on the inference thread (used by job chunks), so online
        batches and job chunks are serialized on the same device in FIFO order."""
        if self._executor is None:
            raise RuntimeError("batcher not started")
        return await asyncio.get_running_loop().run_in_executor(self._executor, fn, *args)

    @staticmethod
    def _fail(batch: list[_Request], exc: BaseException) -> None:
        for r in batch:
            if not r.future.done():
                r.future.set_exception(exc)

    async def _collect(self, batch: list[_Request]) -> None:
        """Fill `batch` in place (so a cancelled collection can still fail what it holds).

        The wait window starts when the FIRST request was enqueued, not when the worker got to
        it: a request that already waited behind a running batch is not delayed again.
        """
        assert self._queue is not None
        batch.append(await self._queue.get())
        deadline = batch[0].t_enqueued + self.max_wait_s
        while len(batch) < self.max_batch_size:
            if not self._queue.empty():
                batch.append(self._queue.get_nowait())
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self._queue.get(), remaining))
            except TimeoutError:
                break

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch: list[_Request] = []
            try:
                await self._collect(batch)
            except asyncio.CancelledError:
                self._fail(batch, RuntimeError("batcher stopped"))
                raise
            batch = [r for r in batch if not r.future.done()]  # callers that timed out / left
            if not batch:
                continue
            gen_k = max(r.beams for r in batch)
            self.n_batches += 1
            self.n_requests += len(batch)
            self.max_batch_seen = max(self.max_batch_seen, len(batch))
            try:
                results = await loop.run_in_executor(
                    self._executor, self.engine.recall_batch, [r.history for r in batch], gen_k
                )
                if len(results) != len(batch):
                    raise RuntimeError(
                        f"engine returned {len(results)} results for {len(batch)} requests"
                    )
            except asyncio.CancelledError:
                self._fail(batch, RuntimeError("batcher stopped"))
                raise
            except Exception as exc:  # the engine is a plug-in: fail this batch, keep serving
                log.exception("engine failed on a batch of %d requests", len(batch))
                self._fail(batch, exc)
                continue
            for r, cands in zip(batch, results, strict=True):
                if r.future.done():
                    continue
                cands = cands[: r.beams]
                if r.exclude:
                    cands = [c for c in cands if c[0] not in r.exclude]
                r.future.set_result(cands[: r.k])
