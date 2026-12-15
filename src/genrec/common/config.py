"""YAML + dotlist configuration loading (OmegaConf)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

REQUIRED_KEYS = ("seed", "data_dir", "output_dir")


def load_config(argv: Sequence[str] | None = None, description: str = "") -> DictConfig:
    """Parse `--config PATH [key=value ...]` and return the merged config.

    Raises FileNotFoundError for a missing config file and ValueError when one of
    `seed`, `data_dir`, `output_dir` is absent.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="path to the stage YAML")
    parser.add_argument("overrides", nargs="*", help="dotlist overrides, e.g. train.lr=1e-3")
    args = parser.parse_args(None if argv is None else list(argv))

    path = Path(args.config)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    cfg = OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(args.overrides))
    if not isinstance(cfg, DictConfig):
        raise ValueError(f"{path}: top level must be a mapping")
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"{path}: missing required top-level keys {missing}")
    return cfg


def config_to_dict(cfg: DictConfig) -> dict:
    """Plain-dict snapshot of a config with interpolations resolved."""
    out = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(out, dict)
    return out
