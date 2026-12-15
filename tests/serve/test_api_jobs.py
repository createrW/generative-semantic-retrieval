import asyncio
import time

import pyarrow as pa
import pyarrow.parquet as pq

from genrec.serve.engine import FakeEngine


async def wait_for_status(client, job_id, wanted=("succeeded", "failed"), timeout=10.0):
    t0 = time.monotonic()
    while True:
        body = (await client.get(f"/v1/recall/jobs/{job_id}")).json()
        if body["status"] in wanted:
            return body
        assert time.monotonic() - t0 < timeout, f"job stuck: {body}"
        await asyncio.sleep(0.01)


async def test_job_lifecycle_and_result_schema(make_app, running, stores):
    history, _ = stores
    app, engine = make_app(job_chunk_size=2)
    users = [f"U{u:05d}" for u in (4, 2, 9, 0, 7)]
    async with running(app) as client:
        r = await client.post("/v1/recall/jobs", json={"user_ids": users, "k": 12})
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        assert r.json() == {"job_id": job_id, "status": "queued"}
        assert r.headers["Location"] == f"/v1/recall/jobs/{job_id}"
        status = await wait_for_status(client, job_id)
    assert status["status"] == "succeeded" and status["error"] is None
    assert status["total"] == 5 and status["done"] == 5
    assert [s for s, _ in engine.calls] == [2, 2, 1]  # chunked execution
    table = pq.read_table(status["result_path"])
    assert table.schema.field("user_idx").type == pa.int32()
    assert table.schema.field("target").type == pa.int32()
    assert table.schema.field("cand_items").type == pa.list_(pa.int32())
    assert table.schema.field("cand_scores").type == pa.list_(pa.float32())
    assert table["user_idx"].to_pylist() == [4, 2, 9, 0, 7]  # one row per requested user, in order
    assert set(table["target"].to_pylist()) == {-1}
    for items, scores in zip(
        table["cand_items"].to_pylist(), table["cand_scores"].to_pylist(), strict=True
    ):
        assert len(items) == 12 and len(set(items)) == 12
        assert scores == sorted(scores, reverse=True)
    expected = engine.recall_batch([history.get("U00004")], 12)[0]
    assert table["cand_items"].to_pylist()[0] == [i for i, _ in expected]


async def test_unknown_job_and_bad_requests(make_app, running):
    app, engine = make_app()
    async with running(app) as client:
        assert (await client.get("/v1/recall/jobs/nope")).status_code == 404
        r = await client.post("/v1/recall/jobs", json={"user_ids": ["U00000", "ghost"], "k": 5})
        assert r.status_code == 404 and r.json() == {"detail": "unknown user_id: ghost"}
        assert (await client.post(
            "/v1/recall/jobs", json={"user_ids": ["U00000"], "k": 51})).status_code == 422
        assert (await client.post("/v1/recall/jobs", json={"user_ids": []})).status_code == 422
        assert (await client.get("/v1/metrics")).json()["jobs"]["queued"] == 0
    assert engine.calls == []


async def test_engine_failure_marks_job_failed_with_message(make_app, running):
    engine = FakeEngine(120, fail_with=RuntimeError("gpu on fire"))
    app, _ = make_app(engine)
    async with running(app) as client:
        job_id = (await client.post(
            "/v1/recall/jobs", json={"user_ids": ["U00000", "U00001"], "k": 5})).json()["job_id"]
        status = await wait_for_status(client, job_id)
        engine.fail_with = None  # the worker survives a failed job
        ok_id = (await client.post(
            "/v1/recall/jobs", json={"user_ids": ["U00000"], "k": 5})).json()["job_id"]
        ok = await wait_for_status(client, ok_id)
    assert status["status"] == "failed" and "gpu on fire" in status["error"]
    assert status["result_path"] is None
    assert ok["status"] == "succeeded"


async def test_online_requests_interleave_with_job_chunks(make_app, running):
    engine = FakeEngine(120, delay_s=0.05)
    app, _ = make_app(engine, job_chunk_size=1, max_wait_ms=0)
    users = [f"U{u:05d}" for u in range(10)]
    async with running(app) as client:
        job_id = (await client.post(
            "/v1/recall/jobs", json={"user_ids": users, "k": 5})).json()["job_id"]
        await wait_for_status(client, job_id, wanted=("running",))
        r = await client.post("/v1/recall", json={"user_id": "U00100", "k": 5})
        mid = (await client.get(f"/v1/recall/jobs/{job_id}")).json()
        final = await wait_for_status(client, job_id)
    assert r.status_code == 200
    assert mid["status"] == "running" and mid["done"] < 10  # served before the job finished
    assert final["status"] == "succeeded"


async def test_shutdown_marks_unfinished_jobs_failed(make_app, running):
    app, _ = make_app(FakeEngine(120, delay_s=0.1), job_chunk_size=1)
    async with running(app) as client:
        job_id = (await client.post(
            "/v1/recall/jobs", json={"user_ids": [f"U{u:05d}" for u in range(20)], "k": 5}
        )).json()["job_id"]
        await wait_for_status(client, job_id, wanted=("running",))
    status = app.state.jobs.get(job_id)  # lifespan exited
    assert status.status == "failed" and "stopped" in status.error and status.done < 20
