"""Asynchronous bulk jobs (HTTP 202 + polling; "asynchronous request-reply").

`POST /v1/recall/jobs` only validates and enqueues; a single worker task of the process runs the
jobs in chunks of `job_chunk_size` users on the batcher's inference thread, so online requests
interleave with job chunks (FIFO) instead of being starved by one long job. Results are written
as one parquet per job in the candidates schema, ready for the downstream ranker. Job rows are
the raw top-k of the model (history items are not removed; the ranker filters them), which keeps
every row exactly k distinct valid items like the offline generator's output.

Job state lives in memory (lost on restart; the parquet files stay). In a multi-replica setting
this class is the seam for an external queue (Redis Streams / Celery workers).
"""

from __future__ import annotations

import asyncio
import uuid

import numpy as np

from genrec.common.logging import get_logger
from genrec.serve.batcher import MicroBatcher
from genrec.serve.schemas import JobStatus
from genrec.serve.stores import UNKNOWN_TARGET, CandidateStore, HistoryStore, ItemIndex

log = get_logger(__name__)


class JobManager:
    def __init__(
        self,
        batcher: MicroBatcher,
        history_store: HistoryStore,
        item_index: ItemIndex,
        store: CandidateStore,
        chunk_size: int,
    ) -> None:
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        self.batcher = batcher
        self.history_store = history_store
        self.item_index = item_index
        self.store = store
        self.chunk_size = chunk_size
        self._jobs: dict[str, JobStatus] = {}
        self._queue: asyncio.Queue[tuple[str, list[str], int]] | None = None
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        self._queue = asyncio.Queue()
        self._task = asyncio.create_task(self._worker(), name="job-worker")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        for job in self._jobs.values():  # nothing will ever finish them: do not leave them hanging
            if job.status in ("queued", "running"):
                job.status, job.error = "failed", "server stopped before the job finished"

    def create(self, user_ids: list[str], k: int) -> str:
        """Register a job and queue it. KeyError (naming the user) when a user is unknown."""
        if self._queue is None:
            raise RuntimeError("job manager not started")
        if not 1 <= k <= self.item_index.n_items:
            raise ValueError(f"k must be in [1, {self.item_index.n_items}], got {k}")
        for u in user_ids:
            if u not in self.history_store:
                raise KeyError(u)
        job_id = uuid.uuid4().hex
        self._jobs[job_id] = JobStatus(
            job_id=job_id, status="queued", total=len(user_ids), done=0
        )
        self._queue.put_nowait((job_id, list(user_ids), k))
        return job_id

    def get(self, job_id: str) -> JobStatus:
        """KeyError when unknown."""
        return self._jobs[job_id].model_copy()

    @property
    def stats(self) -> dict[str, int]:
        counts = {"queued": 0, "running": 0, "succeeded": 0, "failed": 0}
        for j in self._jobs.values():
            counts[j.status] += 1
        return counts

    async def _worker(self) -> None:
        assert self._queue is not None
        while True:
            job_id, user_ids, k = await self._queue.get()
            try:
                await self._run(job_id, user_ids, k)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.exception("job %s failed", job_id)
                job = self._jobs[job_id]
                job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"

    async def _run(self, job_id: str, user_ids: list[str], k: int) -> None:
        job = self._jobs[job_id]
        job.status = "running"
        engine = self.batcher.engine
        items = np.empty((len(user_ids), k), dtype=np.int32)
        scores = np.empty((len(user_ids), k), dtype=np.float32)
        for start in range(0, len(user_ids), self.chunk_size):
            chunk = user_ids[start : start + self.chunk_size]
            histories = [self.history_store.get(u) for u in chunk]
            results = await self.batcher.run_exclusive(engine.recall_batch, histories, k)
            for row, cands in enumerate(results, start=start):
                if len(cands) != k:
                    raise RuntimeError(f"engine returned {len(cands)} candidates, expected {k}")
                items[row] = [c[0] for c in cands]
                scores[row] = [c[1] for c in cands]
            job.done = start + len(chunk)
        user_idx = np.array([self.history_store.user_idx(u) for u in user_ids], dtype=np.int32)
        targets = np.full(len(user_ids), UNKNOWN_TARGET, dtype=np.int32)
        path = await asyncio.to_thread(
            self.store.write, job_id, user_idx, targets, items, scores
        )
        job.result_path = str(path)
        job.status = "succeeded"
