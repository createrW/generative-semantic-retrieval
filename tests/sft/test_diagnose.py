from pathlib import Path

import numpy as np
import pytest
import torch

from genrec.common.io import load_json
from genrec.sft.dataset import NextItemDataset, collate_train, load_sft_table
from genrec.sft.diagnose import (
    code_histogram,
    concentration,
    kl_divergence,
    popularity_reference,
)
from genrec.sft.diagnose import main as diagnose_main

SMOKE_CONFIG = str(Path(__file__).resolve().parents[2] / "configs" / "sft_smoke.yaml")


def test_code_histogram():
    h = code_histogram(np.array([0, 2, 2, 3]), 5)
    assert h.tolist() == [1, 0, 2, 1, 0]
    with pytest.raises(ValueError):
        code_histogram(np.array([5]), 5)


def test_concentration_collapsed_and_uniform():
    collapsed = np.zeros(256)
    collapsed[7] = 1000
    c = concentration(collapsed)
    assert c["top1_share"] == 1.0 and c["top10_share"] == 1.0
    assert c["effective_codes"] == pytest.approx(1.0) and c["n_distinct"] == 1
    assert c["entropy"] == pytest.approx(0.0)

    u = concentration(np.full(256, 3.0))
    assert u["effective_codes"] == pytest.approx(256.0)
    assert u["top1_share"] == pytest.approx(1 / 256)
    assert u["top10_share"] == pytest.approx(10 / 256)
    assert u["n_distinct"] == 256

    two = concentration(np.array([3.0, 1.0, 0.0]))
    assert two["top1_share"] == pytest.approx(0.75)
    assert two["entropy"] == pytest.approx(-(0.75 * np.log(0.75) + 0.25 * np.log(0.25)))
    with pytest.raises(ValueError):
        concentration(np.zeros(4))


def test_kl_divergence():
    p = np.array([5.0, 5.0, 0.0])
    assert kl_divergence(p, p) == pytest.approx(0.0, abs=1e-12)
    # KL(p||q) with p=(.5,.5), q=(.9,.1)
    expected = 0.5 * np.log(0.5 / 0.9) + 0.5 * np.log(0.5 / 0.1)
    assert kl_divergence(np.array([1.0, 1.0]), np.array([9.0, 1.0]), eps=0) == pytest.approx(
        expected
    )
    collapsed = np.array([10.0, 0.0, 0.0, 0.0])
    uniform = np.full(4, 2.5)
    assert kl_divergence(collapsed, uniform) > kl_divergence(uniform, uniform)
    with pytest.raises(ValueError):
        kl_divergence(np.ones(3), np.ones(4))


def test_popularity_reference():
    import pandas as pd

    train = pd.DataFrame({"target": [0, 0, 0, 1, 1, 2, 3]})
    ev = pd.DataFrame({"target": [0, 1, 2, 3, 4]})
    assert popularity_reference(train, ev, n_items=5, k=2) == pytest.approx(2 / 5)
    assert popularity_reference(train, ev, n_items=5, k=5) == pytest.approx(5 / 5)


def test_cli_writes_json_markdown_and_charts(smoke_run, sft_data_dir):
    out = smoke_run / "diag"
    diagnose_main(
        [
            "--config",
            SMOKE_CONFIG,
            f"data_dir={sft_data_dir}",
            f"output_dir={smoke_run}",
            f"diagnose.out_dir={out}",
            "device=cpu",
        ]
    )
    report = load_json(out / "diagnostics.json")
    assert report["n_samples"] == 64 and set(report["levels"]) == {"a", "b", "c", "d"}
    for level in report["levels"].values():
        assert len(level["target_hist"]) == level["codebook_size"]
        assert sum(level["pred_hist"]) == 64
        assert 0.0 <= level["acc_within_level"] <= 1.0
    assert 0.0 <= report["popularity_hr50"] <= 1.0
    assert "mean_pairwise_cosine" in report["embedding_health"]["input_embedding"]
    md = (out / "diagnostics.md").read_text()
    for prefix in "abcd":
        assert f"- level {prefix}: " in md
    assert 0.0 <= report["acc_all4_teacher_forcing"] <= 1.0
    assert (out / "code_histograms.png").stat().st_size > 0
    assert (out / "accuracy_and_concentration.png").stat().st_size > 0


def test_cli_writes_the_json_marker_last(smoke_run, sft_data_dir, monkeypatch):
    """The pipeline skips `diagnose` when diagnostics.json exists: a run that dies while the charts
    are drawn must not leave that marker (the rerun would skip a half-written directory)."""
    import genrec.sft.diagnose as diagnose

    def boom(*args, **kwargs):
        raise RuntimeError("killed while drawing")

    monkeypatch.setattr(diagnose, "_write_charts", boom)
    out = smoke_run / "diag_killed"
    with pytest.raises(RuntimeError, match="killed while drawing"):
        diagnose_main(
            [
                "--config",
                SMOKE_CONFIG,
                f"data_dir={sft_data_dir}",
                f"output_dir={smoke_run}",
                f"diagnose.out_dir={out}",
                "device=cpu",
            ]
        )
    assert not (out / "diagnostics.json").exists()


def _collected(gold, pred):
    gold, pred = np.asarray(gold), np.asarray(pred)
    shape = gold.shape
    return {
        "gold": gold,
        "pred_within": pred,
        "full_argmax_ok": pred == gold,
        "full_argmax_in_level": np.ones(shape, dtype=bool),
        "gold_logprob": np.full(shape, -2.0),
    }


def test_level_report_and_verdict_on_hand_made_predictions():
    from genrec.sft.diagnose import level_report, verdict

    rng = np.random.default_rng(0)
    n = 512
    gold = np.stack([rng.integers(0, 256, n)] * 3 + [rng.integers(0, 2, n)], axis=1)
    sid = np.stack([np.arange(256)] * 3 + [np.arange(256) % 2], axis=1)  # every code used once
    collapsed = np.zeros_like(gold)  # the model always predicts code 0
    rep = level_report(_collected(gold, collapsed), sid)
    assert rep["a"]["pred_concentration"]["top1_share"] == 1.0
    assert rep["a"]["pred_concentration"]["effective_codes"] == pytest.approx(1.0)
    assert rep["a"]["kl_pred_to_target"] > 3.0
    assert rep["a"]["item_utilization"] == {"used_fraction": 1.0, "perplexity": pytest.approx(256)}
    assert rep["a"]["acc_within_level"] == pytest.approx((gold[:, 0] == 0).mean())
    assert rep["a"]["gold_nll"] == pytest.approx(2.0)
    assert rep["d"]["codebook_size"] == 2
    lines = verdict(rep)
    assert all("COLLAPSE SUSPECTED" in line for line in lines[:3])  # a, b, c

    healthy = level_report(_collected(gold, gold), sid)
    assert healthy["a"]["kl_pred_to_target"] == pytest.approx(0.0, abs=1e-9)
    assert healthy["a"]["acc_within_level"] == 1.0
    assert all(": ok." in line for line in verdict(healthy))


def test_collect_teacher_forcing_agrees_with_trainer_eval(tiny_lm, sft_data_dir):
    from genrec.sft.diagnose import collect_teacher_forcing
    from genrec.sft.prompts import PromptBuilder
    from genrec.sft.train import teacher_forcing_eval
    from genrec.sid.vocab import sid_to_token_ids

    tokenizer, model, start = tiny_lm
    sid = np.load(sft_data_dir / "sid" / "sid.npy")
    builder = PromptBuilder(tokenizer, sid_to_token_ids(sid, start), max_history=4)
    table = load_sft_table(sft_data_dir, "val").iloc[:24]
    ds = NextItemDataset(table, builder)
    batches = [collate_train([ds[i] for i in range(j, j + 8)], pad_id=257) for j in (0, 8, 16)]
    got = collect_teacher_forcing(model, batches, start)
    ref = teacher_forcing_eval(model, batches, start)
    assert got["gold"].shape == (24, 4)
    # gold codes are the item SID codes of the targets (not token ids)
    np.testing.assert_array_equal(got["gold"], sid[table["target"].to_numpy()])
    for level, name in enumerate("abcd"):
        acc = (got["pred_within"][:, level] == got["gold"][:, level]).mean()
        assert acc == pytest.approx(ref[f"acc_{name}"])
    assert (got["gold_logprob"] <= 0).all()
    # full-vocabulary argmax right implies the within-level argmax is right too
    assert ((got["pred_within"] == got["gold"]) | ~got["full_argmax_ok"]).all()


def test_embedding_health_detects_identical_sid_rows(tiny_lm):
    import copy

    from genrec.sft.diagnose import embedding_health
    from genrec.sid.vocab import NUM_SID_TOKENS

    _, model, start = tiny_lm
    model = copy.deepcopy(model)
    w = model.get_input_embeddings().weight
    with torch.no_grad():
        w[start : start + NUM_SID_TOKENS] = w[start]  # all 770 rows identical (the failure case)
    h = embedding_health(model, start)["input_embedding"]
    assert all(v == pytest.approx(1.0, abs=1e-5) for v in h["mean_pairwise_cosine"].values())
    assert h["sid_rows_norm"]["std"] == pytest.approx(0.0, abs=1e-6)
    with torch.no_grad():
        w[start : start + NUM_SID_TOKENS] = torch.randn(NUM_SID_TOKENS, w.shape[1])
    h = embedding_health(model, start)["input_embedding"]
    assert all(abs(h["mean_pairwise_cosine"][p]) < 0.1 for p in "abc")  # level d has 2 rows


def test_help_exits_cleanly():
    from genrec.sft.build_dataset import main as build_main

    for entry in (diagnose_main, build_main):
        with pytest.raises(SystemExit) as exc:
            entry(["--help"])
        assert exc.value.code == 0
