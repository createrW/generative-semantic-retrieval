from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from omegaconf import OmegaConf

from genrec.serve.app import create_app
from genrec.serve.engine import FakeEngine
from genrec.serve.stores import HistoryStore, ItemIndex

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "serve.yaml"


@pytest.fixture
def make_cfg(tmp_path, synthetic_data_dir):
    def make(**serve_overrides):
        cfg = OmegaConf.load(CONFIG)
        cfg.data_dir = str(synthetic_data_dir)
        cfg.device = "cpu"
        cfg.serve.store_dir = str(tmp_path / "jobs")
        cfg.serve.max_wait_ms = 5
        cfg.serve.refresh_delay_ms = 5
        for k, v in serve_overrides.items():
            cfg.serve[k] = v
        return cfg

    return make


@pytest.fixture
def stores(synthetic_data_dir):
    """Fresh (mutable) stores per test."""
    return HistoryStore.from_data_dir(synthetic_data_dir), ItemIndex.from_data_dir(
        synthetic_data_dir
    )


@pytest.fixture
def make_app(make_cfg, stores):
    """make_app(engine=None, **serve_overrides) -> (app, engine); fake engine by default."""
    history, items = stores

    def make(engine=None, **serve_overrides):
        engine = engine or FakeEngine(items.n_items)
        cfg = make_cfg(**serve_overrides)
        return create_app(engine, cfg, history_store=history, item_index=items), engine

    return make


@asynccontextmanager
async def _running(app):
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


@pytest.fixture
def running():
    """`async with running(app) as client:` enters the app lifespan and yields an httpx client."""
    return _running
