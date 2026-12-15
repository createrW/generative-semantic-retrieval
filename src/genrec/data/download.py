"""Fetch the raw Amazon Reviews 2023 files from the Hugging Face dataset repo (idempotent)."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig

from genrec.common.config import load_config
from genrec.common.logging import get_logger

log = get_logger(__name__)

# A file that already exists with at least this many bytes is considered downloaded.
MIN_BYTES_RATINGS = 1_000_000
MIN_BYTES_META = 100_000_000
MIN_BYTES_SPLIT = 100_000


def official_split_target(repo_path: str) -> str:
    """`benchmark/5core/last_out/X.valid.csv` -> `official_split/last_out.valid.csv`."""
    name = Path(repo_path).name  # e.g. Industrial_and_Scientific.valid.csv
    parts = name.split(".")
    if len(parts) < 3:
        raise ValueError(f"unexpected official split file name: {repo_path}")
    return f"official_split/last_out.{parts[-2]}.{parts[-1]}"


def plan_downloads(cfg: DictConfig) -> list[tuple[str, str, int]]:
    """Return (repo_path, path relative to data/raw, minimum plausible bytes)."""
    ds = cfg.dataset
    plan = [
        (str(ds.ratings_file), "ratings_5core.csv", MIN_BYTES_RATINGS),
        (str(ds.meta_file), "meta.jsonl", MIN_BYTES_META),
    ]
    for p in ds.official_split_files:
        plan.append((str(p), official_split_target(str(p)), MIN_BYTES_SPLIT))
    return plan


def is_present(path: Path, min_bytes: int) -> bool:
    return path.is_file() and path.stat().st_size >= min_bytes


def fetch_one(repo_id: str, repo_path: str, dest: Path) -> None:
    """Download `repo_path` from the dataset repo and move it to `dest` (atomic replace)."""
    from huggingface_hub import hf_hub_download  # lazy: keeps `--help` and tests light

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".hf_stage_") as stage:
        got = hf_hub_download(
            repo_id=repo_id, repo_type="dataset", filename=repo_path, local_dir=stage
        )
        shutil.move(got, dest.with_name(dest.name + ".part"))
    dest.with_name(dest.name + ".part").replace(dest)


def download_all(cfg: DictConfig) -> dict[str, str]:
    """Download every missing raw file; return {relative path: 'present' | 'downloaded'}."""
    raw = Path(cfg.data_dir) / "raw"
    status: dict[str, str] = {}
    for repo_path, rel, min_bytes in plan_downloads(cfg):
        dest = raw / rel
        if is_present(dest, min_bytes):
            log.info("skip %s (already present, %d bytes)", dest, dest.stat().st_size)
            status[rel] = "present"
            continue
        log.info("downloading %s -> %s", repo_path, dest)
        fetch_one(str(cfg.dataset.repo_id), repo_path, dest)
        if not is_present(dest, min_bytes):
            raise RuntimeError(f"{dest}: downloaded file smaller than {min_bytes} bytes")
        status[rel] = "downloaded"
    return status


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config(argv, description="Download the raw Amazon Reviews 2023 files")
    status = download_all(cfg)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
