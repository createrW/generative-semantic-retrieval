"""Download planning and the skip-if-present rule (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from genrec.data import download as dl


def _cfg(tmp_path: Path):
    return OmegaConf.load("configs/data.yaml") | OmegaConf.create({"data_dir": str(tmp_path)})


def test_plan_targets_and_official_split_names(tmp_path: Path):
    plan = dl.plan_downloads(_cfg(tmp_path))
    rels = [rel for _, rel, _ in plan]
    assert rels[:2] == ["ratings_5core.csv", "meta.jsonl"]
    assert rels[2:] == [f"official_split/last_out.{s}.csv" for s in ("train", "valid", "test")]
    with pytest.raises(ValueError):
        dl.official_split_target("x.csv")


def test_present_files_are_skipped_and_missing_are_fetched(tmp_path: Path, monkeypatch):
    raw = tmp_path / "raw"
    (raw / "official_split").mkdir(parents=True)
    (raw / "ratings_5core.csv").write_bytes(b"x" * dl.MIN_BYTES_RATINGS)
    (raw / "official_split" / "last_out.train.csv").write_bytes(b"x" * dl.MIN_BYTES_SPLIT)
    fetched: list[str] = []

    def fake_fetch(repo_id: str, repo_path: str, dest: Path) -> None:
        fetched.append(dest.name)
        dest.write_bytes(b"x" * dl.MIN_BYTES_META)

    monkeypatch.setattr(dl, "fetch_one", fake_fetch)
    status = dl.download_all(_cfg(tmp_path))
    assert status["ratings_5core.csv"] == "present"
    assert status["official_split/last_out.train.csv"] == "present"
    assert status["meta.jsonl"] == "downloaded"
    assert sorted(fetched) == [
        "last_out.test.csv", "last_out.valid.csv", "meta.jsonl"
    ]


def test_too_small_download_fails(tmp_path: Path, monkeypatch):

    def tiny_fetch(repo_id: str, repo_path: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")

    monkeypatch.setattr(dl, "fetch_one", tiny_fetch)
    with pytest.raises(RuntimeError, match="smaller than"):
        dl.download_all(_cfg(tmp_path))


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as exc:
        dl.main(["--help"])
    assert exc.value.code == 0
