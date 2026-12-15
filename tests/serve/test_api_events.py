import asyncio


async def test_event_invalidates_cache_without_refresh(make_app, running, stores):
    history, items = stores
    app, engine = make_app(refresh_on_event=False)
    before = len(history.get("U00007"))
    async with running(app) as client:
        a = (await client.post("/v1/recall", json={"user_id": "U00007", "k": 5})).json()
        assert len(app.state.cache) == 1
        seen = set(history.get("U00007"))
        new_item = next(i for i in range(items.n_items) if i not in seen)
        ev = await client.post(
            "/v1/events",
            json={"user_id": "U00007", "item_id": items.asin(new_item), "timestamp": 1700000000000},
        )
        assert ev.status_code == 202
        assert ev.json() == {"accepted": True, "refresh_scheduled": False}
        assert len(app.state.cache) == 0  # invalidated
        b = (await client.post("/v1/recall", json={"user_id": "U00007", "k": 5})).json()
    assert len(history.get("U00007")) == before + 1 and history.get("U00007")[-1] == new_item
    assert a["cache_hit"] is False and b["cache_hit"] is False
    assert new_item not in {c["item_idx"] for c in b["candidates"]}  # now part of the history
    assert len(engine.calls) == 2


async def test_event_triggers_background_refresh_that_repopulates_cache(make_app, running, stores):
    history, items = stores
    app, engine = make_app(refresh_on_event=True)
    async with running(app) as client:
        await client.post("/v1/recall", json={"user_id": "U00008", "k": 50})
        new_item = next(i for i in range(items.n_items) if i not in set(history.get("U00008")))
        ev = await client.post(
            "/v1/events", json={"user_id": "U00008", "item_id": items.asin(new_item)}
        )
        assert ev.json() == {"accepted": True, "refresh_scheduled": True}
        await asyncio.gather(*app.state.refresh_tasks)
        calls_after_refresh = len(engine.calls)
        r = (await client.post("/v1/recall", json={"user_id": "U00008", "k": 50})).json()
        metrics = (await client.get("/v1/metrics")).json()
    assert r["cache_hit"] is True and len(engine.calls) == calls_after_refresh
    assert calls_after_refresh == 2 and metrics["refreshes"] == 1


async def test_event_burst_is_coalesced_into_one_refresh(make_app, running, stores):
    _, items = stores
    app, engine = make_app(refresh_on_event=True, refresh_delay_ms=50)
    async with running(app) as client:
        for i in (1, 2, 3):
            r = await client.post(
                "/v1/events", json={"user_id": "U00009", "item_id": items.asin(i)}
            )
            assert r.status_code == 202
        await asyncio.gather(*app.state.refresh_tasks)
        metrics = (await client.get("/v1/metrics")).json()
    assert metrics["events"] == 3 and metrics["refreshes"] == 1 and len(engine.calls) == 1


async def test_event_for_new_user_creates_history(make_app, running, stores):
    history, items = stores
    app, _ = make_app(refresh_on_event=False)
    async with running(app) as client:
        ev = await client.post(
            "/v1/events", json={"user_id": "newcomer", "item_id": items.asin(9)}
        )
        r = await client.post("/v1/recall", json={"user_id": "newcomer", "k": 5})
    assert ev.status_code == 202 and history.get("newcomer") == [9]
    assert r.status_code == 200 and len(r.json()["candidates"]) == 5


async def test_event_with_unknown_item_is_422_and_changes_nothing(make_app, running, stores):
    history, _ = stores
    app, _ = make_app()
    before = history.get("U00000")
    async with running(app) as client:
        r = await client.post("/v1/events", json={"user_id": "U00000", "item_id": "NOPE"})
        bad = await client.post("/v1/events", json={"user_id": "U00000"})
    assert r.status_code == 422 and r.json() == {"detail": "unknown item_id: NOPE"}
    assert bad.status_code == 422 and history.get("U00000") == before
