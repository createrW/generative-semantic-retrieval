"""Copy the small result files into docs/results/ with stable names and write index.json.

Plain stdlib; no torch.  Idempotent: re-running overwrites the copies from the current sources.
Missing sources are recorded as "missing" in index.json, never invented.

    .venv/bin/python scripts/docs/collect_results.py [--root .]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path


def _mtime(p: Path) -> str:
    return dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")


def _write_json(obj: object, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


class Collector:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.out = root / "docs" / "results"
        self.out.mkdir(parents=True, exist_ok=True)
        self.index: list[dict] = []

    def _entry(self, name: str, src: str, extra: dict | None = None, src_path: Path | None = None):
        e = {"name": name, "source": src, "status": "missing", "mtime": None}
        if src_path is not None and src_path.exists():
            e.update(status="present", mtime=_mtime(src_path))
        if extra:
            e.update(extra)
        self.index.append(e)

    def copy(self, src_rel: str, name: str, *, drop: str | None = None, history_name: str | None = None):
        """Copy one JSON file; optionally move the key `drop` into a separate `history_name` file."""
        src = self.root / src_rel
        if not src.exists():
            self._entry(name, src_rel)
            if history_name:
                self._entry(history_name, src_rel)
            return
        data = json.loads(src.read_text())
        if drop and isinstance(data, dict) and drop in data:
            hist = data.pop(drop)
            if history_name:
                _write_json(hist, self.out / history_name)
                self._entry(history_name, src_rel, {"note": f"key '{drop}' of the source"}, src)
        _write_json(data, self.out / name)
        extra = None
        if drop:
            extra = {"note": f"key '{drop}' moved to {history_name}" if history_name
                     else f"key '{drop}' dropped"}
        self._entry(name, src_rel, extra, src)

    def glob(self, pattern: str, namer, label: str, **kw):
        hits = sorted(self.root.glob(pattern))
        if not hits:
            self._entry(label, pattern)  # whole pattern missing
            return
        for p in hits:
            self.copy(str(p.relative_to(self.root)), namer(p), **kw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    root = Path(ap.parse_args().root).resolve()
    c = Collector(root)

    c.copy("data/processed/stats.json", "data_stats.json")
    c.copy("data/features/meta.json", "features_meta.json")
    c.copy("data/fusion/metrics.json", "fusion_gated_metrics.json",
           drop="history", history_name="fusion_gated_history.json")
    c.copy("data/fusion/ablation.json", "fusion_ablation.json")
    c.glob("data/fusion/variants/*/metrics.json",
           lambda p: f"fusion_variant_{p.parent.name}_metrics.json",
           "fusion_variant_<name>_metrics.json", drop="history")
    c.copy("data/sid/stats.json", "sid_stats.json")
    c.copy("data/sid/train_metrics.json", "sid_train_metrics.json")
    c.copy("data/sft/stats.json", "sft_stats.json")
    c.glob("outputs/sft/*/summary.json", lambda p: f"sft_{p.parent.name}_summary.json",
           "sft_<run>_summary.json")
    c.glob("outputs/sft/*/metrics.json", lambda p: f"sft_{p.parent.name}_metrics.json",
           "sft_<run>_metrics.json")
    c.glob("outputs/sft/*/diagnostics/diagnostics.json",
           lambda p: f"sft_{p.parent.parent.name}_diagnostics.json", "sft_<run>_diagnostics.json")
    c.glob("outputs/candidates/*/*.metrics.json",
           lambda p: f"candidates_{p.parent.name}_{p.name.removesuffix('.metrics.json')}_metrics.json",
           "candidates_<run>_<split>_metrics.json")

    _write_json(
        {"generated": dt.datetime.now().isoformat(timespec="seconds"),
         "root": str(root), "files": c.index},
        c.out / "index.json",
    )
    for e in c.index:
        print(f"{e['status']:8s} {e['name']:55s} <- {e['source']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
