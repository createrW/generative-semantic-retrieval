"""Shared SFT fixtures: sft tables + one smoke training run on the tiny model (CPU)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from genrec.sft.build_dataset import main as build_main
from genrec.sft.train import main as train_main

REPO = Path(__file__).resolve().parents[2]
SMOKE_CONFIG = str(REPO / "configs" / "sft_smoke.yaml")


@pytest.fixture(scope="session")
def sft_data_dir(synthetic_data_dir, tmp_path_factory) -> Path:
    """Writable copy of the synthetic data with data/sft/*.parquet built by the CLI."""
    d = tmp_path_factory.mktemp("sft_data")
    shutil.copytree(synthetic_data_dir, d, dirs_exist_ok=True)
    build_main(["--config", SMOKE_CONFIG, f"data_dir={d}"])
    return d


@pytest.fixture(scope="session")
def smoke_run(sft_data_dir, tmp_path_factory) -> Path:
    """Output directory of one two-stage smoke run (warm-up + full) on the tiny model."""
    out = tmp_path_factory.mktemp("sft_run") / "run"
    train_main(["--config", SMOKE_CONFIG, f"data_dir={sft_data_dir}", f"output_dir={out}"])
    return out
