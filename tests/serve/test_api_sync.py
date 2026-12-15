import asyncio

import numpy as np

from genrec.serve.engine import FakeEngine


async def test_recall_by_user_follows_schema(make_app, running, stores):
    history, items = stores
    app, engine = make_app()
    async with running(app) as client:
        r = await client.post("/v1/recall", json={"user_id": "U00001", "k": 10})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"user_id", "candidates", "cache_hit", "latency_ms"}
    assert body["user_id"] == "U00001" and body["cache_hit"] is False
    assert body["latency_ms"] > 0
    cands = body["candidates"]
    assert len(cands) == 10 and len({c["item_id"] for c in cands}) == 10
    for c in cands:
        assert set(c) == {"item_id", "item_idx", "sid", "score"}
        assert items.asin(c["item_idx"]) == c["item_id"] and items.sid(c["item_idx"]) == c["sid"]
    scores = [c["score"] for c in cands]
    assert scores == sorted(scores, reverse=True)
    seen = set(history.get("U00001"))
    assert not seen & {c["item_idx"] for c in cands}  # exclude_history defaults to true
    assert len(engine.calls) == 1


async def test_exclude_history_false_keeps_seen_items_and_extra_beams_are_used(
    make_app, running, stores
):
    history, items = stores
    app, engine = make_app(max_beams=80)
    seen = history.get("U00002")
    async with running(app) as client:
        keep = (await client.post(
            "/v1/recall", json={"user_id": "U00002", "k": 20, "exclude_history": False}
        )).json()["candidates"]
        drop = (await client.post(
            "/v1/recall", json={"user_id": "U00002", "k": 20, "exclude_history": True}
        )).json()["candidates"]
    assert len(keep) == 20 and len(drop) == 20
    assert engine.calls[0] == (1, 20)
    assert engine.calls[1] == (1, 20 + len(set(seen)))  # extra beams to survive the exclusion
    assert not set(seen) & {c["item_idx"] for c in drop}


async def test_explicit_history_wins_over_user_id(make_app, running, stores):
    _, items = stores
    app, engine = make_app()
    hist = [items.asin(3), items.asin(4)]
    async with running(app) as client:
        r = await client.post(
            "/v1/recall", json={"user_id": "U00000", "history": hist, "k": 5}
        )
        only = await client.post("/v1/recall", json={"history": hist, "k": 5})
    assert r.status_code == 200 and only.status_code == 200
    assert only.json()["user_id"] is None
    assert [c["item_id"] for c in r.json()["candidates"]] == [
        c["item_id"] for c in only.json()["candidates"]
    ]
    assert not {3, 4} & {c["item_idx"] for c in r.json()["candidates"]}


async def test_concurrent_requests_are_micro_batched(make_app, running):
    app, engine = make_app(max_batch_size=8, max_wait_ms=50)
    async with running(app) as client:
        rs = await asyncio.gather(*(
            client.post("/v1/recall", json={"user_id": f"U{u:05d}", "k": 50}) for u in range(16)
        ))
    assert all(r.status_code == 200 for r in rs)
    for r in rs:
        ids = [c["item_id"] for c in r.json()["candidates"]]
        assert len(ids) == 50 and len(set(ids)) == 50
    sizes = [s for s, _ in engine.calls]
    assert sum(sizes) == 16 and len(sizes) < 16 and max(sizes) <= 8


async def test_cache_hit_skips_the_engine(make_app, running):
    app, engine = make_app()
    async with running(app) as client:
        a = (await client.post("/v1/recall", json={"user_id": "U00005", "k": 7})).json()
        b = (await client.post("/v1/recall", json={"user_id": "U00005", "k": 7})).json()
        other_k = (await client.post("/v1/recall", json={"user_id": "U00005", "k": 8})).json()
        metrics = (await client.get("/v1/metrics")).json()
    assert a["cache_hit"] is False and b["cache_hit"] is True and other_k["cache_hit"] is False
    assert a["candidates"] == b["candidates"]
    assert len(engine.calls) == 2
    assert metrics["requests"] == 3 and metrics["cache_hits"] == 1
    assert metrics["cache"]["hits"] == 1 and metrics["batcher"]["n_batches"] == 2


async def test_backpressure_503_with_retry_after(make_app, running):
    engine = FakeEngine(120, delay_s=0.3)
    app, _ = make_app(engine, max_queue=1, max_batch_size=1, max_wait_ms=0)
    async with running(app) as client:
        rs = await asyncio.gather(*(
            client.post("/v1/recall", json={"user_id": f"U{u:05d}", "k": 5}) for u in range(5)
        ))
        health = await client.get("/healthz")
    codes = sorted(r.status_code for r in rs)
    assert 503 in codes and 200 in codes and set(codes) <= {200, 503}
    for r in rs:
        if r.status_code == 503:
            assert r.json() == {"detail": "overloaded"} and r.headers["Retry-After"] == "1"
    assert health.status_code == 200  # the loop stayed responsive


async def test_request_timeout_is_504(make_app, running):
    app, _ = make_app(FakeEngine(120, delay_s=0.4), request_timeout_s=0.05)
    async with running(app) as client:
        r = await client.post("/v1/recall", json={"user_id": "U00000", "k": 5})
    assert r.status_code == 504 and r.json() == {"detail": "timeout"}


async def test_engine_failure_is_500_and_service_survives(make_app, running):
    engine = FakeEngine(120, fail_with=RuntimeError("boom"))
    app, _ = make_app(engine)
    async with running(app) as client:
        r = await client.post("/v1/recall", json={"user_id": "U00000", "k": 5})
        engine.fail_with = None
        ok = await client.post("/v1/recall", json={"user_id": "U00000", "k": 5})
    assert r.status_code == 500 and r.json() == {"detail": "inference error"}
    assert ok.status_code == 200


async def test_error_matrix(make_app, running, stores):
    _, items = stores
    app, engine = make_app()
    async with running(app) as client:
        post = client.post
        r404 = await post("/v1/recall", json={"user_id": "ghost"})
        assert r404.status_code == 404 and r404.json() == {"detail": "unknown user_id"}
        r422 = await post("/v1/recall", json={"history": [items.asin(1), "NOPE"]})
        assert r422.status_code == 422 and r422.json() == {"detail": "unknown item_id: NOPE"}
        assert (await post("/v1/recall", json={"k": 5})).status_code == 422  # neither
        assert (await post("/v1/recall", json={"user_id": "U00000", "k": 0})).status_code == 422
        too_big = await post("/v1/recall", json={"user_id": "U00000", "k": 51})
        assert too_big.status_code == 422  # pydantic-shaped body, config-dependent bound
        assert too_big.json()["detail"][0]["loc"] == ["body", "k"]
        assert (await post("/v1/recall", json={"history": []})).status_code == 422
    assert engine.calls == []  # nothing reached the model


async def test_healthz_and_metrics(make_app, running):
    app, _ = make_app()
    async with running(app) as client:
        h = (await client.get("/healthz")).json()
        m = (await client.get("/v1/metrics")).json()
    assert h["status"] == "ok" and h["n_items"] == 120 and h["n_users"] == 200
    assert m["latency_ms_p50"] is None and m["batcher"]["n_batches"] == 0
    assert {"cache", "jobs", "batcher", "requests"} <= set(m)


class _ConstantEngine(FakeEngine):
    """Always ranks item 0, 1, 2, ... whatever the history: makes exclusion observable."""

    def recall_batch(self, histories, k):
        self.calls.append((len(histories), k))
        return [[(i, -float(i)) for i in range(k)] for _ in histories]


async def test_exclude_history_removes_items_the_model_ranks_highest(make_app, running, stores):
    _, items = stores
    app, engine = make_app(_ConstantEngine(items.n_items))
    hist = [items.asin(0), items.asin(2), items.asin(2)]  # repeated item: excluded once
    async with running(app) as client:
        drop = (await client.post("/v1/recall", json={"history": hist, "k": 4})).json()
        keep = (await client.post(
            "/v1/recall", json={"history": hist, "k": 4, "exclude_history": False})).json()
    assert [c["item_idx"] for c in drop["candidates"]] == [1, 3, 4, 5]
    assert [c["item_idx"] for c in keep["candidates"]] == [0, 1, 2, 3]
    assert engine.calls == [(1, 4 + 2), (1, 4)]


async def test_event_during_inflight_request_cannot_leave_a_stale_cache_entry(
    make_app, running, stores
):
    """The cache key hashes the history: a result computed for the pre-event history is stored
    under a key that no post-event request can hit."""
    history, items = stores
    new_item = next(i for i in range(items.n_items) if i not in set(history.get("U00011")))
    app, engine = make_app(FakeEngine(items.n_items, delay_s=0.2), refresh_on_event=False)
    async with running(app) as client:
        slow = asyncio.create_task(client.post("/v1/recall", json={"user_id": "U00011", "k": 5}))
        await asyncio.sleep(0.05)  # in flight, computed from the old history
        await client.post("/v1/events", json={"user_id": "U00011", "item_id": items.asin(new_item)})
        await slow
        after = (await client.post("/v1/recall", json={"user_id": "U00011", "k": 5})).json()
    assert after["cache_hit"] is False and len(engine.calls) == 2
    assert new_item not in {c["item_idx"] for c in after["candidates"]}


def test_fake_engine_is_deterministic_and_distinct():
    e = FakeEngine(50, seed=1)
    a = e.recall_batch([[1, 2], [3]], 10)
    b = e.recall_batch([[1, 2], [3]], 10)
    assert a == b and all(len({i for i, _ in row}) == 10 for row in a)
    assert np.all(np.diff([s for _, s in a[0]]) <= 0)
