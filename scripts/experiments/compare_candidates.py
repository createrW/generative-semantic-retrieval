"""Compare candidate files of the SAME split / SAME users: how much of a difference between runs
(or epochs) could be noise of the user sample?

Usage:
  .venv/bin/python -I scripts/experiments/compare_candidates.py --split val --data-dir data \
      --run a=outputs/candidates/a/val.parquet --run b=outputs/candidates/b/val.parquet \
      [--ref a] [--k 10 50] [--bootstrap 2000] [--seed 0] [--json out.json]

Metrics come from genrec.common.metrics, candidates are validated by genrec.infer.evaluate.
Resampling users measures only the user-sample noise, never the variance between training runs.
Exit code 2 on invalid input (mismatched users, K too small, bad candidates, bad arguments).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from genrec.common.metrics import ranking_metrics, ranks_from_candidates
from genrec.infer.evaluate import validate_candidates

NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
BUCKETS = ("head", "torso", "tail", "cold")
BOOT_CHUNK = 100
NOISE_CLAUSE = "this says nothing about the training noise (seeds)"


class InputError(Exception):
    """Invalid input; the CLI reports it and exits with code 2."""


# ---------------------------------------------------------------- loading


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_runs(specs: Sequence[str]) -> list[tuple[str, Path]]:
    runs: list[tuple[str, Path]] = []
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep or not path:
            raise InputError(f"--run expects NAME=PATH, got {spec!r}")
        if not NAME_RE.match(name):
            raise InputError(f"run name {name!r} must match [A-Za-z0-9_.-]+")
        if name in [n for n, _ in runs]:
            raise InputError(f"duplicate run name {name!r}")
        runs.append((name, Path(path)))
    if len(runs) < 2:
        raise InputError("at least two --run NAME=PATH are required")
    return runs


def catalogue_size(data_dir: Path) -> int:
    """Same definition as genrec.infer.evaluate.main: number of rows of sid/sid.npy."""
    sid = data_dir / "sid" / "sid.npy"
    if sid.is_file():
        return int(np.load(sid, mmap_mode="r").shape[0])
    items = data_dir / "processed" / "items.parquet"
    if items.is_file():
        return int(len(pd.read_parquet(items)))
    raise InputError(f"cannot determine the catalogue size: neither {sid} nor {items} exists")


def load_run(path: Path, n_items: int, ks: Sequence[int]) -> dict:
    if not path.is_file():
        raise InputError(f"{path} not found")
    df = pd.read_parquet(path)
    try:
        k_cand = len(df["cand_items"].iloc[0])
        validate_candidates(df, n_items, k_cand)
    except (ValueError, KeyError, IndexError) as e:
        raise InputError(f"{path}: invalid candidates: {e}") from e
    if k_cand < max(ks):
        raise InputError(f"{path}: K={k_cand} is smaller than the largest --k {max(ks)}")
    return {
        "path": path,
        "K": k_cand,
        "user_idx": df["user_idx"].to_numpy().astype(np.int64),
        "target": df["target"].to_numpy().astype(np.int64),
        "items": np.stack(df["cand_items"].to_numpy()).astype(np.int64),
    }


def check_same_users(names: Sequence[str], runs: Sequence[dict]) -> None:
    ref = runs[0]
    for name, run in zip(names[1:], runs[1:], strict=True):
        if len(run["user_idx"]) != len(ref["user_idx"]):
            raise InputError(
                f"{name} has {len(run['user_idx'])} rows, {names[0]} has {len(ref['user_idx'])}"
            )
        for col in ("user_idx", "target"):
            bad = np.flatnonzero(run[col] != ref[col])
            if bad.size:
                r = int(bad[0])
                raise InputError(
                    f"{col} differs between {names[0]} and {name} at row {r}: "
                    f"{int(ref[col][r])} vs {int(run[col][r])}"
                )


# ---------------------------------------------------------------- popularity


def popularity(train_targets: np.ndarray, n_items: int) -> dict:
    """Training-target counts, bucket of every item and bucket boundaries.

    Items with a count are sorted by count (desc, ties by item id). head = the items whose
    cumulative count BEFORE them is < 1/3 of all training targets (the item crossing the boundary
    is included), torso = same for 2/3, tail = the rest; cold = count 0.
    """
    counts = np.bincount(train_targets, minlength=n_items).astype(np.int64)
    if len(counts) > n_items:
        raise InputError("training targets contain item ids outside the catalogue")
    total = int(counts.sum())
    order = np.lexsort((np.arange(n_items), -counts))
    order = order[counts[order] > 0]
    before = np.cumsum(counts[order]) - counts[order]
    bucket = np.full(n_items, BUCKETS.index("cold"), dtype=np.int8)
    b = np.where(before * 3 < total, 0, np.where(before * 3 < 2 * total, 1, 2))
    bucket[order] = b
    # mid-rank percentile of the count among all catalogue items
    srt = np.sort(counts)
    less = np.searchsorted(srt, counts, side="left")
    leq = np.searchsorted(srt, counts, side="right")
    percentile = 100.0 * (less + leq) / (2.0 * n_items)
    info = {}
    for i, name in enumerate(BUCKETS):
        sel = counts[bucket == i]
        info[name] = {
            "n_items": int(sel.size),
            "min_count": int(sel.min()) if sel.size else None,
            "max_count": int(sel.max()) if sel.size else None,
            "train_target_share": float(sel.sum() / total) if total else 0.0,
        }
    return {
        "counts": counts,
        "bucket": bucket,
        "percentile": percentile,
        "info": info,
        "n_train_targets": total,
    }


# ---------------------------------------------------------------- per-run statistics


def user_hits_gains(ranks: np.ndarray, ks: Sequence[int]) -> tuple[dict, dict]:
    present = ranks > 0
    gain = 1.0 / np.log2(np.where(present, ranks, 1) + 1.0)
    hits = {k: present & (ranks <= k) for k in ks}
    gains = {k: np.where(hits[k], gain, 0.0) for k in ks}
    return hits, gains


def read_saved_metrics(path: Path) -> dict | None:
    p = path.with_name(path.name.removesuffix(".parquet") + ".metrics.json")
    return json.loads(p.read_text()) if p.is_file() else None


def run_summary(run: dict, ks: Sequence[int], pop: dict, n_items: int) -> dict:
    items, target = run["items"], run["target"]
    ranks = run["ranks"]
    saved = read_saved_metrics(run["path"])
    all_ks = sorted(set(ks) | {int(m[3:]) for m in (saved or {}) if m.startswith("HR@")})
    all_ks = [k for k in all_ks if k <= run["K"]]
    metrics = ranking_metrics(ranks, all_ks)
    out: dict = {
        "metrics": {m: metrics[m] for k in ks for m in (f"HR@{k}", f"NDCG@{k}")},
        "coverage_all_K": float(len(np.unique(items)) / n_items),
    }
    if saved is None:
        out["metrics_json_match"] = None
    else:
        keys = [m for m in metrics if m in saved]
        out["metrics_json_match"] = bool(keys) and all(
            abs(metrics[m] - float(saved[m])) <= 1e-9 for m in keys
        )
        out["metrics_json_keys_compared"] = keys
    head = pop["bucket"] == BUCKETS.index("head")
    for k in ks:
        top = items[:, :k]
        out[f"coverage@{k}"] = float(len(np.unique(top)) / n_items)
        out[f"mean_pop_percentile@{k}"] = float(pop["percentile"][top].mean())
        out[f"head_slot_share@{k}"] = float(head[top].mean())
    tb = pop["bucket"][target]
    hits, _ = user_hits_gains(ranks, ks)
    out["buckets"] = {
        name: {
            "n_users": int((tb == i).sum()),
            **{
                f"HR@{k}": (float(hits[k][tb == i].mean()) if (tb == i).any() else None)
                for k in ks
            },
        }
        for i, name in enumerate(BUCKETS)
    }
    return out


# ---------------------------------------------------------------- paired statistics


def mcnemar(ref_only: int, other_only: int) -> tuple[float, str]:
    n = ref_only + other_only
    if n == 0:
        return 1.0, "exact"
    if n < 25:
        p = 2.0 * stats.binom.cdf(min(ref_only, other_only), n, 0.5)
        return float(min(1.0, p)), "exact"
    chi2 = (abs(ref_only - other_only) - 1.0) ** 2 / n
    return float(stats.chi2.sf(chi2, 1)), "chi2_continuity"


def mean_jaccard(a: np.ndarray, b: np.ndarray, k: int, chunk: int = 2000) -> float:
    """Mean over users of |A∩B| / |A∪B| for the top-k sets (items are distinct per row)."""
    total = 0.0
    for s in range(0, len(a), chunk):
        x, y = a[s : s + chunk, :k], b[s : s + chunk, :k]
        inter = (x[:, :, None] == y[:, None, :]).sum(axis=(1, 2))
        total += float((inter / (2.0 * k - inter)).sum())
    return total / len(a)


def bootstrap_diffs(diffs: dict[str, np.ndarray], n_boot: int, seed: int) -> dict[str, np.ndarray]:
    """Resample users with replacement; every array in `diffs` (per-user other - ref values)
    gets the SAME resamples. Returns {key: [n_boot] resampled mean differences}."""
    n = len(next(iter(diffs.values())))
    rng = np.random.default_rng(seed)
    out = {key: np.empty(n_boot) for key in diffs}
    for s in range(0, n_boot, BOOT_CHUNK):
        m = min(BOOT_CHUNK, n_boot - s)
        idx = rng.integers(0, n, size=(m, n))
        for key, d in diffs.items():
            out[key][s : s + m] = d[idx].mean(axis=1)
    return out


def fmt_p(p: float) -> str:
    return "p < 1e-6" if p < 1e-6 else f"p = {p:.3g}"


def reading(k: int, c: dict) -> str:
    def part(label: str, d: float, lo: float, hi: float) -> str:
        return f"{label} {100 * d:+.2f} pp, 95% CI [{100 * lo:+.2f}, {100 * hi:+.2f}]"

    hr, nd = c["hr"], c["ndcg"]
    p = c["mcnemar_p"]
    hr_sig = hr["ci_low"] > 0 or hr["ci_high"] < 0
    verdict = (
        "larger than the user-sample noise"
        if hr_sig and p < 0.05
        else "within the user-sample noise (the interval contains 0 or McNemar p >= 0.05)"
    )
    nd_sig = nd["ci_low"] > 0 or nd["ci_high"] < 0
    nd_txt = "NDCG interval excludes 0" if nd_sig else "NDCG interval contains 0"
    return (
        f"{c['other']} vs {c['ref']} at k={k}: "
        f"{part('HR difference', hr['diff'], hr['ci_low'], hr['ci_high'])}, "
        f"McNemar {fmt_p(p)}: {verdict}; "
        f"{part('NDCG difference', nd['diff'], nd['ci_low'], nd['ci_high'])} ({nd_txt}); "
        f"{NOISE_CLAUSE}"
    )


def compare(
    names: Sequence[str], runs: dict[str, dict], ref: str, ks: Sequence[int], n_boot: int, seed: int
) -> list[dict]:
    others = [n for n in names if n != ref]
    uh = {n: user_hits_gains(runs[n]["ranks"], ks) for n in names}
    diffs: dict[str, np.ndarray] = {}
    for o in others:
        for k in ks:
            diffs[f"{o}|hr|{k}"] = uh[o][0][k].astype(np.float64) - uh[ref][0][k]
            diffs[f"{o}|ndcg|{k}"] = uh[o][1][k] - uh[ref][1][k]
    boot = bootstrap_diffs(diffs, n_boot, seed)
    out = []
    for o in others:
        for k in ks:
            hr_ref, hr_o = uh[ref][0][k], uh[o][0][k]
            both = int((hr_ref & hr_o).sum())
            ref_only = int((hr_ref & ~hr_o).sum())
            other_only = int((~hr_ref & hr_o).sum())
            p, kind = mcnemar(ref_only, other_only)
            c = {
                "ref": ref,
                "other": o,
                "k": k,
                "both": both,
                "ref_only": ref_only,
                "other_only": other_only,
                "mcnemar_p": p,
                "mcnemar_test": kind,
                "mean_jaccard": mean_jaccard(runs[ref]["items"], runs[o]["items"], k),
            }
            for key, metric in (("hr", "hr"), ("ndcg", "ndcg")):
                b = boot[f"{o}|{metric}|{k}"]
                c[key] = {
                    "diff": float(diffs[f"{o}|{metric}|{k}"].mean()),
                    "ci_low": float(np.percentile(b, 2.5)),
                    "ci_high": float(np.percentile(b, 97.5)),
                }
            c["reading"] = reading(k, c)
            out.append(c)
    return out


# ---------------------------------------------------------------- output


def render(result: dict) -> str:
    ks, names = result["k"], list(result["runs"])
    lines = [
        f"# Candidate comparison, split={result['split']}, n_users={result['n_users']}, "
        f"reference={result['ref']}, bootstrap={result['bootstrap']} (seed {result['seed']})",
        "",
        "## Per run",
        "",
        "| run | "
        + " | ".join(
            f"HR@{k} | NDCG@{k} | cov@{k} | pop pct@{k} | head slots@{k}" for k in ks
        )
        + " | metrics.json equal |",
        "|---|" + "---|" * (5 * len(ks) + 1),
    ]
    for n in names:
        r = result["runs"][n]
        m = r["metrics"]
        cells = []
        for k in ks:
            cells += [
                f"{m[f'HR@{k}']:.4f}",
                f"{m[f'NDCG@{k}']:.4f}",
                f"{r[f'coverage@{k}']:.4f}",
                f"{r[f'mean_pop_percentile@{k}']:.1f}",
                f"{r[f'head_slot_share@{k}']:.3f}",
            ]
        eq = r["metrics_json_match"]
        lines.append(f"| {n} | " + " | ".join(cells) + f" | {'n/a' if eq is None else eq} |")
    lines += ["", "## Popularity buckets of the target (training-split target counts)", ""]
    lines += ["| bucket | items | count range | share of training targets |", "|---|---|---|---|"]
    for b, i in result["popularity"]["buckets"].items():
        rng_txt = "-" if i["min_count"] is None else f"{i['min_count']}..{i['max_count']}"
        lines.append(f"| {b} | {i['n_items']} | {rng_txt} | {i['train_target_share']:.3f} |")
    lines += ["", "| run | bucket | users | " + " | ".join(f"HR@{k}" for k in ks) + " |"]
    lines.append("|---|---|---|" + "---|" * len(ks))
    for n in names:
        for b, v in result["runs"][n]["buckets"].items():
            hrs = " | ".join("-" if v[f"HR@{k}"] is None else f"{v[f'HR@{k}']:.4f}" for k in ks)
            lines.append(f"| {n} | {b} | {v['n_users']} | {hrs} |")
    lines += ["", "## Paired comparison against the reference", ""]
    lines += [
        "| other | k | both | ref only | other only | dHR (pp) | HR 95% CI (pp) | "
        "dNDCG (pp) | NDCG 95% CI (pp) | McNemar | p | Jaccard |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in result["comparisons"]:
        h, d = c["hr"], c["ndcg"]
        lines.append(
            f"| {c['other']} | {c['k']} | {c['both']} | {c['ref_only']} | {c['other_only']} | "
            f"{100 * h['diff']:+.2f} | [{100 * h['ci_low']:+.2f}, {100 * h['ci_high']:+.2f}] | "
            f"{100 * d['diff']:+.2f} | [{100 * d['ci_low']:+.2f}, {100 * d['ci_high']:+.2f}] | "
            f"{c['mcnemar_test']} | {c['mcnemar_p']:.3g} | {c['mean_jaccard']:.3f} |"
        )
    lines += ["", "## Reading", ""]
    lines += [f"- {c['reading']}" for c in result["comparisons"]]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--data-dir", default="data", type=Path)
    ap.add_argument("--run", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--ref", default=None, help="reference run name (default: the first run)")
    ap.add_argument("--k", type=int, nargs="+", default=[10, 50])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=Path, default=None, dest="json_out")
    return ap


def analyse(args: argparse.Namespace) -> dict:
    spec = parse_runs(args.run)
    names = [n for n, _ in spec]
    ref = args.ref or names[0]
    if ref not in names:
        raise InputError(f"--ref {ref!r} is not one of the runs {names}")
    ks = sorted(set(args.k))
    if min(ks) < 1 or args.bootstrap < 1:
        raise InputError("--k and --bootstrap must be positive")
    names = [ref] + [n for n in names if n != ref]
    paths = dict(spec)
    data_dir = Path(args.data_dir)
    n_items = catalogue_size(data_dir)
    runs = {n: load_run(paths[n], n_items, ks) for n in names}
    check_same_users(names, [runs[n] for n in names])
    for r in runs.values():
        r["ranks"] = ranks_from_candidates(r["items"], r["target"])
    train_path = data_dir / "sft" / "train.parquet"
    if not train_path.is_file():
        raise InputError(f"{train_path} not found")
    train_targets = pd.read_parquet(train_path, columns=["target"])["target"].to_numpy()
    pop = popularity(train_targets.astype(np.int64), n_items)
    summaries = {n: run_summary(runs[n], ks, pop, n_items) for n in names}
    for n in names:
        summaries[n].update(path=str(paths[n]), sha256=sha256_file(paths[n]), K=runs[n]["K"])
    return {
        "split": args.split,
        "data_dir": str(data_dir),
        "n_users": int(len(runs[ref]["user_idx"])),
        "n_items": n_items,
        "k": ks,
        "ref": ref,
        "seed": args.seed,
        "bootstrap": args.bootstrap,
        "interval": "percentile 95%, paired user resampling with replacement",
        "caveat": NOISE_CLAUSE,
        "popularity": {
            "source": str(train_path),
            "n_train_targets": pop["n_train_targets"],
            "buckets": pop["info"],
        },
        "runs": summaries,
        "comparisons": compare(names, runs, ref, ks, args.bootstrap, args.seed),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = analyse(args)
    except InputError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
    print(render(result))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
