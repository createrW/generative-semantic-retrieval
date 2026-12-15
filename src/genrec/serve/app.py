"""FastAPI recall service: sync micro-batched, async-job and near-line paths in one process.

One process owns one model replica. Inference never runs on the event loop: requests are queued
into `MicroBatcher`, whose single worker thread calls `engine.recall_batch` (see batcher.py).

Request paths
  * sync      `POST /v1/recall`            cache -> micro-batched beam search -> response
  * async job `POST /v1/recall/jobs`       202 + `GET /v1/recall/jobs/{job_id}` polling;
                                           result = candidates parquet for the downstream ranker
  * near-line `POST /v1/events`            append interaction, invalidate the user's cache
                                           entries, schedule one coalesced background refresh
  * `GET /healthz`, `GET /v1/metrics`

Run (real model, needs `outputs/sft/.../last` and `data/{processed,sid}`):

    python -m genrec.serve.app --config configs/serve.yaml [model_dir=... device=cpu]

Examples:

    curl -s localhost:8000/v1/recall -H 'content-type: application/json' \\
      -d '{"user_id": "AE...", "k": 50}'
    curl -s localhost:8000/v1/recall -H 'content-type: application/json' \\
      -d '{"history": ["B0...", "B0..."], "k": 10, "exclude_history": true}'
    curl -s -i localhost:8000/v1/recall/jobs -H 'content-type: application/json' \\
      -d '{"user_ids": ["AE...", "AF..."], "k": 50}'          # 202 + job_id
    curl -s localhost:8000/v1/recall/jobs/<job_id>             # status, result_path
    curl -s localhost:8000/v1/events -H 'content-type: application/json' \\
      -d '{"user_id": "AE...", "item_id": "B0...", "timestamp": 1700000000000}'
    curl -s localhost:8000/v1/metrics

Error matrix: 404 unknown user_id / job_id, 422 unknown item_id / bad k / neither user_id nor
history, 503 + Retry-After queue full, 504 request timeout, 500 engine failure.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import deque
from collections.abc import Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from omegaconf import DictConfig

from genrec.common.config import load_config
from genrec.common.logging import get_logger
from genrec.common.seed import seed_everything
from genrec.serve.batcher import MicroBatcher, QueueFullError
from genrec.serve.engine import GenerativeRecallEngine, RecallEngine
from genrec.serve.jobs import JobManager
from genrec.serve.schemas import (
    Candidate,
    EventRequest,
    EventResponse,
    JobCreated,
    JobRequest,
    JobStatus,
    RecallRequest,
    RecallResponse,
)
from genrec.serve.stores import CandidateCache, CandidateStore, HistoryStore, ItemIndex

log = get_logger(__name__)

Pairs = list[tuple[int, float]]


def _history_digest(tail: Sequence[int], exclusion: Sequence[int]) -> str:
    h = hashlib.blake2b(digest_size=12)
    h.update(np.asarray(tail, dtype=np.int64).tobytes())
    h.update(b"|")
    h.update(np.asarray(exclusion, dtype=np.int64).tobytes())
    return h.hexdigest()


def create_app(
    engine: RecallEngine,
    cfg: DictConfig,
    *,
    history_store: HistoryStore | None = None,
    item_index: ItemIndex | None = None,
) -> FastAPI:
    """Build the service around an injected engine (a fake one in tests, no GPU needed).

    `history_store` / `item_index` default to the artifacts under `cfg.data_dir`.
    """
    sc = cfg.serve
    if item_index is None:
        item_index = ItemIndex.from_data_dir(cfg.data_dir)
    if history_store is None:
        history_store = HistoryStore.from_data_dir(cfg.data_dir)
    items, users = item_index, history_store
    max_k, max_beams = int(sc.max_k), int(sc.max_beams)
    max_history = int(getattr(engine, "max_history", None) or sc.max_history)
    timeout_s = float(sc.request_timeout_s)

    batcher = MicroBatcher(
        engine, int(sc.max_batch_size), float(sc.max_wait_ms), int(sc.max_queue)
    )
    cache = CandidateCache(int(sc.cache_max_entries), float(sc.cache_ttl_s))
    jobs = JobManager(batcher, users, items, CandidateStore(Path(sc.store_dir)),
                      int(sc.job_chunk_size))
    refresh_tasks: set[asyncio.Task] = set()
    refresh_waiting: set[str] = set()
    counters = {"requests": 0, "cache_hits": 0, "errors_503": 0, "errors_504": 0,
                "errors_500": 0, "events": 0, "refreshes": 0}
    latencies: deque[float] = deque(maxlen=1000)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await batcher.start()
        await jobs.start()
        try:
            yield
        finally:
            for task in list(refresh_tasks):
                task.cancel()
            await asyncio.gather(*refresh_tasks, return_exceptions=True)
            await jobs.stop()
            await batcher.stop()

    app = FastAPI(title="genrec recall service", lifespan=lifespan)
    app.state.batcher, app.state.jobs, app.state.cache = batcher, jobs, cache
    app.state.history_store, app.state.item_index = users, items
    app.state.engine, app.state.refresh_tasks = engine, refresh_tasks

    # ---- shared recall path (sync endpoint and near-line refresh) ----------------------------
    async def recall_pairs(
        user_id: str | None, history: list[int], k: int, exclude_history: bool
    ) -> tuple[Pairs, bool]:
        """cache -> micro-batcher. Raises HTTPException 503 / 504 / 500."""
        exclusion = sorted(set(history)) if exclude_history else []
        key = (user_id or "", _history_digest(history[-max_history:], exclusion), k,
               exclude_history)
        cached = cache.get(key)
        if cached is not None:
            return cached, True
        beams = k
        if exclude_history:
            beams = min(k + len(exclusion), max(max_beams, k))
        beams = min(beams, items.n_items)
        k = min(k, beams)
        try:
            pairs = await asyncio.wait_for(
                batcher.submit(history, k, frozenset(exclusion) if exclusion else None, beams),
                timeout=timeout_s,
            )
        except QueueFullError:
            counters["errors_503"] += 1
            raise HTTPException(503, "overloaded", headers={"Retry-After": "1"}) from None
        except TimeoutError:
            counters["errors_504"] += 1
            raise HTTPException(504, "timeout") from None
        except Exception:
            counters["errors_500"] += 1
            log.exception("inference error")
            raise HTTPException(500, "inference error") from None
        cache.put(key, pairs)
        return pairs, False

    def to_items(asins: Sequence[str]) -> list[int]:
        out = []
        for a in asins:
            try:
                out.append(items.idx(a))
            except KeyError:
                raise HTTPException(422, f"unknown item_id: {a}") from None
        return out

    def check_k(k: int) -> None:
        if not 1 <= k <= max_k:  # same 422 body shape as a pydantic validation error
            raise RequestValidationError([{
                "type": "value_error", "loc": ("body", "k"),
                "msg": f"k must be in [1, {max_k}]", "input": k,
            }])

    # ---- endpoints ---------------------------------------------------------------------------
    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok", "n_items": items.n_items, "n_users": len(users),
                "queue_depth": batcher.stats["queue_depth"]}

    @app.get("/v1/metrics")
    async def metrics() -> dict:
        lat = np.asarray(latencies) if latencies else None
        return {
            **counters,
            "latency_ms_p50": None if lat is None else float(np.percentile(lat, 50)),
            "latency_ms_p95": None if lat is None else float(np.percentile(lat, 95)),
            "batcher": batcher.stats,
            "cache": cache.stats,
            "jobs": jobs.stats,
        }

    @app.post("/v1/recall", response_model=RecallResponse)
    async def recall(req: RecallRequest) -> RecallResponse:
        t0 = time.perf_counter()
        check_k(req.k)
        if req.history is not None:  # explicit history wins over user_id
            history = to_items(req.history)
        else:
            assert req.user_id is not None
            try:
                history = users.get(req.user_id)
            except KeyError:
                raise HTTPException(404, "unknown user_id") from None
        counters["requests"] += 1
        pairs, hit = await recall_pairs(req.user_id, history, req.k, req.exclude_history)
        counters["cache_hits"] += int(hit)
        latency_ms = (time.perf_counter() - t0) * 1000
        latencies.append(latency_ms)
        return RecallResponse(
            user_id=req.user_id,
            candidates=[
                Candidate(item_id=items.asin(i), item_idx=i, sid=items.sid(i), score=s)
                for i, s in pairs
            ],
            cache_hit=hit,
            latency_ms=latency_ms,
        )

    @app.post("/v1/recall/jobs", status_code=202, response_model=JobCreated)
    async def create_job(req: JobRequest, response: Response) -> JobCreated:
        check_k(req.k)
        try:
            job_id = jobs.create(req.user_ids, req.k)
        except KeyError as e:
            raise HTTPException(404, f"unknown user_id: {e.args[0]}") from None
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        response.headers["Location"] = f"/v1/recall/jobs/{job_id}"
        return JobCreated(job_id=job_id)

    @app.get("/v1/recall/jobs/{job_id}", response_model=JobStatus)
    async def job_status(job_id: str) -> JobStatus:
        try:
            return jobs.get(job_id)
        except KeyError:
            raise HTTPException(404, "unknown job_id") from None

    async def refresh(user_id: str) -> None:
        """Near-line refresh: recompute and re-cache the user's default candidates."""
        await asyncio.sleep(float(sc.refresh_delay_ms) / 1000.0)  # coalescing window
        refresh_waiting.discard(user_id)
        try:
            await recall_pairs(user_id, users.get(user_id), min(int(sc.num_beams), max_k), True)
            counters["refreshes"] += 1
        except HTTPException as e:  # overload / timeout: the TTL and the sync path cover it
            log.warning("refresh of %s dropped: %s", user_id, e.detail)

    @app.post("/v1/events", status_code=202, response_model=EventResponse)
    async def events(req: EventRequest) -> EventResponse:
        (item_idx,) = to_items([req.item_id])
        users.append(req.user_id, item_idx)  # store first, then invalidate (cache-aside order)
        cache.invalidate_user(req.user_id)
        counters["events"] += 1
        scheduled = bool(sc.refresh_on_event)
        if scheduled and req.user_id not in refresh_waiting:  # else coalesced into the waiting one
            refresh_waiting.add(req.user_id)
            task = asyncio.create_task(refresh(req.user_id))
            refresh_tasks.add(task)
            task.add_done_callback(refresh_tasks.discard)
        return EventResponse(accepted=True, refresh_scheduled=scheduled)

    return app


def main(argv: Sequence[str] | None = None) -> None:
    import uvicorn

    cfg = load_config(argv, description="Serve the generative recall model over HTTP")
    seed_everything(int(cfg.seed))
    engine = GenerativeRecallEngine.from_config(cfg)
    app = create_app(engine, cfg)
    uvicorn.run(app, host=str(cfg.serve.host), port=int(cfg.serve.port))


if __name__ == "__main__":
    main()
