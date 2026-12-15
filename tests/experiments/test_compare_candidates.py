"""scripts/experiments/compare_candidates.py on synthetic candidate files (tmp_path only)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from genrec.common.metrics import ranking_metrics, ranks_from_candidates

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "compare_candidates_under_test", ROOT / "scripts/experiments/compare_candidates.py"
)
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

N_ITEMS = 30
K = 5
REF_RANKS = [1, 2, 3, 0, 0, 4, 0, 1, 0, 2]
OTHER_RANKS = [1, 0, 2, 3, 1, 0, 0, 0, 0, 2]


def make_df(ranks, targets=None, k=K, n_items=N_ITEMS):
    """One row per user; the target sits at 1-based `rank` (0 = absent from the list)."""
    n = len(ranks)
    targets = list(range(n)) if targets is None else list(targets)
    rows = []
    for u, (r, t) in enumerate(zip(ranks, targets, strict=True)):
        filler = [i for i in range(n_items) if i != t][:k]
        row = filler[:k]
        if r:
            row = [i for i in filler if i != t][: k - 1]
            row.insert(r - 1, t)
        rows.append(
            {
                "user_idx": np.int32(u),
                "target": np.int32(t),
                "cand_items": np.array(row, dtype=np.int32),
                "cand_scores": np.linspace(0, -1, k).astype(np.float32),
            }
        )
    return pd.DataFrame(rows)


def write_data(root: Path, train_targets, n_items=N_ITEMS) -> Path:
    (root / "sid").mkdir(parents=True)
    (root / "sft").mkdir()
    np.save(root / "sid" / "sid.npy", np.zeros((n_items, 4), dtype=np.int16))
    pd.DataFrame(
        {"user_idx": np.zeros(len(train_targets), np.int32), "target": np.int32(train_targets)}
    ).to_parquet(root / "sft" / "train.parquet")
    return root


@pytest.fixture
def env(tmp_path):
    data = write_data(tmp_path / "data", [0, 0, 0, 0, 1, 1, 2, 3, 3, 4])
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    make_df(REF_RANKS).to_parquet(a)
    make_df(OTHER_RANKS).to_parquet(b)
    return tmp_path, data, a, b


def run_cli(data, a, b, *extra):
    out = ["--split", "val", "--data-dir", str(data), "--run", f"ref={a}", "--run", f"oth={b}"]
    return cc.main(out + list(extra))


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as e:
        cc.main(["--help"])
    assert e.value.code == 0


def test_paired_counts_and_metrics(env, capsys):
    tmp, data, a, b = env
    js = tmp / "out.json"
    assert run_cli(data, a, b, "--k", "3", "5", "--bootstrap", "200", "--json", str(js)) == 0
    res = json.loads(js.read_text())
    c3 = next(c for c in res["comparisons"] if c["k"] == 3)
    assert (c3["both"], c3["ref_only"], c3["other_only"]) == (3, 2, 2)
    assert c3["hr"]["diff"] == 0.0
    for name, ranks in (("ref", REF_RANKS), ("oth", OTHER_RANKS)):
        expect = ranking_metrics(np.array(ranks), [3, 5])
        for m, v in expect.items():
            assert res["runs"][name]["metrics"][m] == v
    ref_items = np.stack(pd.read_parquet(a)["cand_items"].to_numpy())
    assert res["runs"]["ref"]["coverage@3"] == len(np.unique(ref_items[:, :3])) / N_ITEMS
    assert res["n_users"] == 10 and res["seed"] == 0 and res["bootstrap"] == 200
    assert len(res["runs"]["ref"]["sha256"]) == 64
    assert "training noise" in capsys.readouterr().out


def test_ndcg_diff_matches_repo_metric(env):
    tmp, data, a, b = env
    js = tmp / "o.json"
    run_cli(data, a, b, "--k", "5", "--bootstrap", "50", "--json", str(js))
    c = json.loads(js.read_text())["comparisons"][0]
    d = ranking_metrics(np.array(OTHER_RANKS), [5])["NDCG@5"] - ranking_metrics(
        np.array(REF_RANKS), [5]
    )["NDCG@5"]
    assert c["ndcg"]["diff"] == pytest.approx(d, abs=1e-12)


def test_ref_option_swaps_reference(env):
    tmp, data, a, b = env
    js = tmp / "o.json"
    run_cli(data, a, b, "--k", "3", "--bootstrap", "20", "--ref", "oth", "--json", str(js))
    res = json.loads(js.read_text())
    assert res["ref"] == "oth" and res["comparisons"][0]["other"] == "ref"
    assert res["comparisons"][0]["ref_only"] == 2


@pytest.mark.parametrize("b_, c_", [(2, 3), (40, 10), (0, 0), (12, 12)])
def test_mcnemar_matches_scipy(b_, c_):
    p, kind = cc.mcnemar(b_, c_)
    n = b_ + c_
    if n < 25:
        assert kind == "exact"
        expect = 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(b_, c_), n, 0.5))
        if n:
            assert p == pytest.approx(stats.binomtest(min(b_, c_), n, 0.5).pvalue)
        assert p == pytest.approx(expect)
    else:
        assert kind == "chi2_continuity"
        assert p == pytest.approx(stats.chi2.sf((abs(b_ - c_) - 1) ** 2 / n, 1))


def test_mcnemar_known_table():
    p, kind = cc.mcnemar(40, 10)  # chi2 = 29^2/50 = 16.82
    assert kind == "chi2_continuity"
    assert p == pytest.approx(stats.chi2.sf(16.82, 1))
    p, kind = cc.mcnemar(0, 8)  # exact: 2 * 0.5**8
    assert (kind, p) == ("exact", pytest.approx(2 * 0.5**8))


def test_bootstrap_deterministic_and_contains_observed():
    rng = np.random.default_rng(1)
    d = rng.integers(-1, 2, size=300).astype(float)
    x = cc.bootstrap_diffs({"k": d}, 500, seed=7)["k"]
    y = cc.bootstrap_diffs({"k": d}, 500, seed=7)["k"]
    z = cc.bootstrap_diffs({"k": d}, 500, seed=8)["k"]
    assert np.array_equal(x, y) and not np.array_equal(x, z)
    lo, hi = np.percentile(x, [2.5, 97.5])
    assert lo <= d.mean() <= hi


def test_bootstrap_interval_in_json_contains_difference(tmp_path):
    data = write_data(tmp_path / "d", [0, 1, 2, 3])
    rr = [1, 0, 2, 0, 3, 0, 1, 0, 0, 2, 1, 0, 0, 3, 0, 1] * 5
    ro = [1, 1, 0, 0, 0, 2, 1, 0, 0, 2, 1, 1, 0, 0, 0, 0] * 5
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    make_df(rr, [i % 30 for i in range(len(rr))]).to_parquet(a)
    make_df(ro, [i % 30 for i in range(len(rr))]).to_parquet(b)
    outs = []
    for i in range(2):
        js = tmp_path / f"o{i}.json"
        run_cli(data, a, b, "--k", "3", "--bootstrap", "300", "--seed", "5", "--json", str(js))
        outs.append(json.loads(js.read_text())["comparisons"][0])
    assert outs[0] == outs[1]
    for m in ("hr", "ndcg"):
        assert outs[0][m]["ci_low"] <= outs[0][m]["diff"] <= outs[0][m]["ci_high"]


def test_user_mismatch_exits_2(env, capsys):
    tmp, data, a, b = env
    df = make_df(OTHER_RANKS)
    df.loc[[3, 4], ["user_idx"]] = df.loc[[4, 3], ["user_idx"]].to_numpy()
    df.to_parquet(b)
    with pytest.raises(SystemExit) as e:
        run_cli(data, a, b, "--k", "3")
    assert e.value.code == 2
    assert "row 3" in capsys.readouterr().err


def test_k_too_small_exits_2(env, capsys):
    tmp, data, a, b = env
    with pytest.raises(SystemExit) as e:
        run_cli(data, a, b, "--k", "3", "10")
    assert e.value.code == 2
    assert "K=5" in capsys.readouterr().err


def test_single_run_and_bad_name_exit_2(env):
    tmp, data, a, b = env
    for runs in (["--run", f"x={a}"], ["--run", f"x y={a}", "--run", f"z={b}"]):
        with pytest.raises(SystemExit) as e:
            cc.main(["--split", "val", "--data-dir", str(data)] + runs)
        assert e.value.code == 2


def test_popularity_buckets_and_cold_item():
    # counts: item0=4, item1=4, item2=2, item3=1, item4=1, item5 never; total 12
    train = np.array([0] * 4 + [1] * 4 + [2] * 2 + [3, 4])
    pop = cc.popularity(train, 6)
    names = [cc.BUCKETS[i] for i in pop["bucket"]]
    assert names == ["head", "torso", "tail", "tail", "tail", "cold"]
    info = pop["info"]
    assert (info["head"]["n_items"], info["torso"]["n_items"]) == (1, 1)
    assert (info["tail"]["n_items"], info["cold"]["n_items"]) == (3, 1)
    assert (info["tail"]["min_count"], info["tail"]["max_count"]) == (1, 2)
    assert info["cold"]["min_count"] == 0 and info["head"]["min_count"] == 4
    assert pop["percentile"][5] < pop["percentile"][3] < pop["percentile"][0]


def test_bucket_hits_in_run_summary(env):
    tmp, data, a, b = env
    js = tmp / "o.json"
    run_cli(data, a, b, "--k", "3", "--bootstrap", "10", "--json", str(js))
    res = json.loads(js.read_text())
    # train targets [0,0,0,0,1,1,2,3,3,4] total 10: item0 head, item1 torso, rest tail, rest cold
    bk = res["runs"]["ref"]["buckets"]
    assert sum(v["n_users"] for v in bk.values()) == 10
    assert bk["head"]["HR@3"] == 1.0  # user 0 has the target at rank 1


def test_metrics_json_equality_flag(env):
    tmp, data, a, b = env
    df = pd.read_parquet(a)
    items = np.stack(df["cand_items"].to_numpy())
    ranks = ranks_from_candidates(items, df["target"].to_numpy())
    metrics = ranking_metrics(ranks, [1, 3, 5])
    mj = tmp / "a.metrics.json"
    mj.write_text(json.dumps(metrics))
    js = tmp / "o.json"
    run_cli(data, a, b, "--k", "3", "--bootstrap", "10", "--json", str(js))
    res = json.loads(js.read_text())["runs"]
    assert res["ref"]["metrics_json_match"] is True
    assert res["oth"]["metrics_json_match"] is None
    metrics["HR@3"] += 1e-6
    mj.write_text(json.dumps(metrics))
    run_cli(data, a, b, "--k", "3", "--bootstrap", "10", "--json", str(js))
    assert json.loads(js.read_text())["runs"]["ref"]["metrics_json_match"] is False


def test_jaccard():
    a = np.array([[1, 2, 3], [1, 2, 3]])
    b = np.array([[1, 2, 3], [4, 5, 6]])
    assert cc.mean_jaccard(a, b, 3) == pytest.approx(0.5)
    b = np.array([[1, 2, 9], [3, 8, 9]])
    assert cc.mean_jaccard(a, b, 3) == pytest.approx((2 / 4 + 1 / 5) / 2)


def test_asymmetric_counts_sign_and_mcnemar(env):
    # k=3: reference hits users {0,1,2,7,9}, other hits {0,3}: 1 both, 4 ref-only, 1 other-only
    tmp, data, a, _ = env
    asym = [1, 0, 0, 2, 0, 0, 0, 0, 0, 0]
    b = tmp / "asym.parquet"
    make_df(asym).to_parquet(b)
    js = tmp / "o.json"
    run_cli(data, a, b, "--k", "3", "--bootstrap", "100", "--json", str(js))
    c = json.loads(js.read_text())["comparisons"][0]
    assert (c["both"], c["ref_only"], c["other_only"]) == (1, 4, 1)
    assert c["hr"]["diff"] == pytest.approx(-0.3)  # other - reference
    assert c["hr"]["ci_high"] < 0.1 and c["hr"]["ci_low"] <= -0.3 <= c["hr"]["ci_high"] + 1e-12
    assert c["mcnemar_test"] == "exact"
    assert c["mcnemar_p"] == pytest.approx(stats.binomtest(1, 5, 0.5).pvalue)
    expect = ranking_metrics(np.array(asym), [3])["NDCG@3"] - ranking_metrics(
        np.array(REF_RANKS), [3]
    )["NDCG@3"]
    assert c["ndcg"]["diff"] == pytest.approx(expect, abs=1e-12)
    # swapping the reference swaps the two one-sided counts and flips the sign
    run_cli(data, a, b, "--k", "3", "--bootstrap", "100", "--ref", "oth", "--json", str(js))
    s = json.loads(js.read_text())["comparisons"][0]
    assert (s["ref_only"], s["other_only"]) == (1, 4) and s["hr"]["diff"] == pytest.approx(0.3)


def test_bootstrap_uses_same_resample_for_all_series():
    d = np.random.default_rng(3).integers(-1, 2, size=200).astype(float)
    out = cc.bootstrap_diffs({"a": d, "b": d.copy(), "c": -d}, 300, seed=1)
    assert np.array_equal(out["a"], out["b"])
    assert np.array_equal(out["a"], -out["c"])


def test_target_mismatch_exits_2(env, capsys):
    tmp, data, a, b = env
    df = make_df(OTHER_RANKS)
    df.loc[2, "target"] = np.int32(29)
    df.to_parquet(b)
    with pytest.raises(SystemExit) as e:
        run_cli(data, a, b, "--k", "3")
    assert e.value.code == 2
    assert "target differs" in capsys.readouterr().err


def test_bucket_boundary_exact_thirds():
    # counts 2,2,2,1 (total 7); cumulative counts before each item: 0,2,4,6.
    # 2*3 < 7 -> item 1 is still head; 4*3 < 14 -> torso; 6*3 >= 14 -> tail.
    pop = cc.popularity(np.array([0, 0, 1, 1, 2, 2, 3]), 5)
    assert [cc.BUCKETS[i] for i in pop["bucket"]] == ["head", "head", "torso", "tail", "cold"]
