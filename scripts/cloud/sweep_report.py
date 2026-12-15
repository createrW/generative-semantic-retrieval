"""Tabulate the runs of an experiment matrix: state, per-epoch validation, selection, test.

    python scripts/cloud/sweep_report.py [--matrix scripts/carc/matrix.txt] [--root outputs]
    python scripts/cloud/sweep_report.py --root outputs/carc --json   # a copy pulled back

`--root` holds `sft/<run>/` and `candidates/<run>/` (`outputs` here, `outputs/carc` for results
pulled from the cluster). For every matrix row the report shows the run, its splits, its state
(missing / training / validated / selected / complete), the validation metric of every epoch of the
last stage, the selected epoch, and validation and test metrics of BOTH the selected checkpoint and
the fixed recipe (the last epoch), always with `n_samples`.

Test discipline: a test number is printed only when the run's `selection.json` exists, i.e. after
the checkpoint was chosen on validation. A run that was evaluated on test without it shows
`test: hidden`, and a run whose matrix row says `val` but has test files is flagged. A rehearsal
(`INFER_MAX_SAMPLES`, flag `truncated`) is never a result.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from genrec.common.io import load_json

REPO = Path(__file__).resolve().parents[2]
STATES = ("missing", "training", "validated", "selected", "complete")
SHOWN = ("HR@1", "HR@5", "HR@10", "HR@20", "HR@50", "NDCG@10", "NDCG@50", "coverage")


def read_matrix(path: Path) -> list[dict]:
    """Rows `<run> <splits> <effective batch> <config> [overrides ...]`; blank / `#` lines skip.

    Read exactly like `scripts/carc/sweep.sbatch` does (`sed 's/#.*$//'`, drop blank lines, `read`
    splits on whitespace): everything after the first `#` is a comment, no quoting rules.
    """
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        tokens = re.sub(r"#.*$", "", line).split()
        if not tokens:
            continue
        if len(tokens) < 4:
            raise ValueError(f"{path}:{number}: need '<run> <splits> <effective batch> <config>'")
        splits = tokens[1].split(",")
        if not set(splits) <= {"val", "test"} or "val" not in splits:
            raise ValueError(f"{path}:{number}: splits must be val or val,test, got {tokens[1]!r}")
        rows.append(
            {
                "run": tokens[0],
                "splits": splits,
                "effective_batch": int(tokens[2]),
                "config": tokens[3],
                "overrides": tokens[4:],
            }
        )
    return rows


def _load_or_none(path: Path) -> dict | None:
    return load_json(path) if path.is_file() else None


def _metrics(path: Path) -> dict | None:
    """The numbers of a `<split>.metrics.json` (config and paths left out), or None."""
    if not path.is_file():
        return None
    return {
        k: v
        for k, v in load_json(path).items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }


def _epochs_of_last_stage(run_dir: Path, selection: dict | None) -> int | None:
    if selection is not None:
        return len(selection["candidates"])
    config = run_dir / "pipeline_config.yaml"
    if config.is_file():
        from omegaconf import OmegaConf

        stages = OmegaConf.to_container(OmegaConf.load(config), resolve=False)["stages"]  # type: ignore[index]
        return int(stages[-1]["epochs"])
    return None


def report_run(row: dict, root: Path, metric: str) -> dict:
    """Everything known about one matrix row (JSON-able). Never contains test numbers of a run
    whose `selection.json` is missing."""
    run = row["run"]
    run_dir, cand = root / "sft" / run, root / "candidates" / run
    selection_path = run_dir / "selection.json"
    selection = load_json(selection_path) if selection_path.is_file() else None
    out: dict = {
        "run": run,
        "splits": row["splits"],
        "config": row["config"],
        "state": "missing",
        "epochs": None,
        "val_by_epoch": {},
        "selected_epoch": None,
        "fixed_epoch": None,
        "n_samples": None,
        "val_selected": None,
        "val_fixed": None,
        "test_selected": None,
        "test_fixed": None,
        "test": "not requested",
        "flags": [],
        "metric": metric,
    }
    if not run_dir.is_dir() and not cand.is_dir():
        return out

    epochs = _epochs_of_last_stage(run_dir, selection)
    out["epochs"] = epochs
    val_fixed = _metrics(cand / "val.metrics.json")
    by_epoch: dict[str, float] = {}
    for epoch_dir in sorted((cand / "epochs").glob("*"), key=lambda p: p.name.zfill(6)):
        found = _metrics(epoch_dir / "val.metrics.json")
        if found is not None and metric in found:
            by_epoch[epoch_dir.name] = found[metric]
    if val_fixed is not None and metric in val_fixed:
        by_epoch[str(epochs) if epochs else "last"] = val_fixed[metric]
    out["val_by_epoch"] = by_epoch
    if val_fixed is not None:
        out["n_samples"] = val_fixed.get("n_samples")
    out["val_fixed"] = val_fixed
    out["fixed_epoch"] = epochs

    # a rehearsal (INFER_MAX_SAMPLES) says so in the selection and in its metrics' config snapshot
    val_config = (_load_or_none(cand / "val.metrics.json") or {}).get("config") or {}
    if (selection is not None and selection.get("truncated")) or val_config.get("max_samples"):
        out["flags"].append("truncated")

    test_files = sorted(p.name for p in cand.rglob("test.*")) if cand.is_dir() else []
    if "test" not in row["splits"] and test_files:
        out["flags"].append("test_present_in_a_validation_only_row")
    if selection is None:
        out["state"] = "validated" if val_fixed is not None else "training"
        if test_files:
            out["test"] = "hidden (no selection.json)"
        return out

    out["selected_epoch"] = selection["selected"]["epoch"]
    out["fixed_epoch"] = selection["fixed"]["epoch"]
    out["n_samples"] = selection.get("n_samples", out["n_samples"])
    if selection.get("test_files_before_selection"):
        out["flags"].append("test_files_existed_before_selection")
    out["val_selected"] = _metrics(cand / "selected" / "val.metrics.json")
    wants_test = "test" in row["splits"]
    if wants_test:
        out["test_fixed"] = _metrics(cand / "test.metrics.json")
        out["test_selected"] = _metrics(cand / "selected" / "test.metrics.json")
        out["test"] = "shown"
    done = not wants_test or (out["test_fixed"] is not None and out["test_selected"] is not None)
    out["state"] = "complete" if done else "selected"
    return out


def build_report(matrix: Path, root: Path, metric: str) -> dict:
    rows = [report_run(r, root, metric) for r in read_matrix(matrix)]
    return {"matrix": str(matrix), "root": str(root), "metric": metric, "rows": rows}


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.2f}"


def _line(label: str, metrics: dict | None, metric: str) -> str:
    if metrics is None:
        return f"    {label:<15} -"
    parts = [f"{k} {_pct(metrics[k])}" for k in SHOWN if k in metrics and k != "coverage"]
    cov = f"  coverage {_pct(metrics['coverage'])}" if "coverage" in metrics else ""
    return f"    {label:<15} n={metrics.get('n_samples', '?')}  {'  '.join(parts)}{cov}"


def format_report(report: dict) -> str:
    metric = report["metric"]
    out = [
        f"matrix {report['matrix']} | root {report['root']} | selection metric {metric} (percent)",
        "validation of every epoch of the last stage, then the selected checkpoint and the fixed "
        "recipe (last epoch); test only after selection.json exists",
        "",
    ]
    for r in report["rows"]:
        epochs = "  ".join(
            f"e{k}{'*' if str(r['selected_epoch']) == k else ''} {_pct(v)}"
            for k, v in r["val_by_epoch"].items()
        )
        flags = f"  !! {', '.join(r['flags'])}" if r["flags"] else ""
        out.append(
            f"{r['run']:<26} {','.join(r['splits']):<9} {r['state']:<9} "
            f"{epochs or 'no validation yet'}{flags}"
        )
        if r["state"] in ("selected", "complete"):
            out.append(
                f"    selected epoch {r['selected_epoch']} | fixed recipe epoch {r['fixed_epoch']} "
                f"| n_samples {r['n_samples']}"
            )
            out.append(_line("val selected", r["val_selected"], metric))
            out.append(_line("val fixed", r["val_fixed"], metric))
            if r["test"] == "shown":
                out.append(_line("test selected", r["test_selected"], metric))
                out.append(_line("test fixed", r["test_fixed"], metric))
        elif r["test"].startswith("hidden"):
            out.append(f"    test: {r['test']}")
    counts = {s: sum(r["state"] == s for r in report["rows"]) for s in STATES}
    out += ["", "states: " + ", ".join(f"{s} {n}" for s, n in counts.items() if n)]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--matrix", default=str(REPO / "scripts/carc/matrix.txt"))
    p.add_argument("--root", default="outputs", help="holds sft/<run>/ and candidates/<run>/")
    p.add_argument("--metric", default="HR@50")
    p.add_argument("--json", action="store_true", help="print machine-readable JSON only")
    args = p.parse_args(None if argv is None else list(argv))
    report = build_report(Path(args.matrix), Path(args.root), args.metric)
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
