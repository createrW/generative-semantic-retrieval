import json

import numpy as np
import pandas as pd
import pytest

from genrec.infer.evaluate import evaluate_candidates, main, validate_candidates
from genrec.infer.generate import write_candidates


def frame(items, scores, targets):
    return pd.DataFrame(
        {
            "user_idx": np.arange(len(items), dtype=np.int32),
            "target": np.asarray(targets, dtype=np.int32),
            "cand_items": [np.asarray(r, dtype=np.int32) for r in items],
            "cand_scores": [np.asarray(r, dtype=np.float32) for r in scores],
        }
    )


ITEMS = [[3, 1, 2, 0], [0, 1, 2, 3], [2, 3, 0, 1], [1, 0, 3, 2]]
SCORES = [[-1.0, -2.0, -3.0, -4.0]] * 4


def test_metrics_match_hand_computation():
    df = frame(ITEMS, SCORES, targets=[1, 0, 1, 2])
    # ranks: row0 target 1 -> 2; row1 target 0 -> 1; row2 target 1 -> 4; row3 target 2 -> 4
    m = evaluate_candidates(df, n_items=6, ks=(1, 2, 4))
    assert m["n_samples"] == 4 and m["K"] == 4
    assert m["HR@1"] == pytest.approx(1 / 4)
    assert m["HR@2"] == pytest.approx(2 / 4)
    assert m["HR@4"] == pytest.approx(1.0)
    assert m["NDCG@2"] == pytest.approx((1 / np.log2(3) + 1) / 4)
    assert m["NDCG@4"] == pytest.approx((1 / np.log2(3) + 1 + 2 * (1 / np.log2(5))) / 4)
    assert m["coverage"] == pytest.approx(4 / 6)
    assert m["coverage@10"] == pytest.approx(4 / 6)


def test_target_absent_is_a_miss():
    df = frame(ITEMS, SCORES, targets=[5, 5, 5, 5])
    m = evaluate_candidates(df, n_items=6, ks=(1, 4))
    assert m["HR@4"] == 0.0 and m["NDCG@4"] == 0.0


@pytest.mark.parametrize(
    "items, scores, match",
    [
        ([[0, 0, 1, 2]], [[-1, -2, -3, -4]], "duplicate"),
        ([[0, 1, 2]], [[-1, -2, -3]], "exactly K"),
        ([[0, 1, 2, 9]], [[-1, -2, -3, -4]], "outside"),
        ([[0, 1, 2, 3]], [[-4, -2, -3, -1]], "increasing"),
        ([[0, 1, 2, 3]], [[-1, -2, -3, -np.inf]], "non-finite"),
    ],
)
def test_malformed_rows_raise(items, scores, match):
    df = frame(items, scores, targets=[0])
    with pytest.raises(ValueError, match=match):
        validate_candidates(df, n_items=6, k=4)


def test_wrong_length_among_good_rows_raises():
    df = frame([[0, 1, 2, 3], [0, 1, 2]], [[-1, -2, -3, -4], [-1, -2, -3]], targets=[0, 0])
    with pytest.raises(ValueError, match="exactly K"):
        validate_candidates(df, n_items=6, k=4)


def test_missing_column_raises_value_error():
    df = frame(ITEMS, SCORES, [0, 0, 0, 0]).drop(columns=["cand_scores"])
    with pytest.raises(ValueError, match="missing columns"):
        evaluate_candidates(df, 6)
    with pytest.raises(ValueError, match="missing columns"):
        validate_candidates(df, 6, 4)


def test_required_k_rejects_uniformly_short_rows():
    df = frame(ITEMS, SCORES, [0, 0, 0, 0])  # every row has 4 candidates
    assert evaluate_candidates(df, 6, ks=(1, 4), k=4)["K"] == 4
    with pytest.raises(ValueError, match="exactly K=5"):
        evaluate_candidates(df, 6, ks=(1, 4), k=5)


def test_k_larger_than_candidates_raises():
    with pytest.raises(ValueError, match="only K"):
        evaluate_candidates(frame(ITEMS, SCORES, [0, 0, 0, 0]), 6, ks=(1, 5))


def test_cli_writes_metrics_json(tmp_path):
    data = tmp_path / "data"
    (data / "sid").mkdir(parents=True)
    np.save(data / "sid" / "sid.npy", np.zeros((6, 4), dtype=np.int16))
    out = tmp_path / "out"
    write_candidates(
        out / "val.parquet",
        np.arange(4),
        np.array([1, 0, 1, 2]),
        np.array(ITEMS),
        np.array(SCORES, dtype=np.float32),
    )
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"seed: 0\ndata_dir: {data}\noutput_dir: {out}\nsplit: val\n")
    main(["--config", str(cfg)])
    metrics = json.loads((out / "val.metrics.json").read_text())
    assert metrics["n_samples"] == 4
    assert metrics["HR@1"] == pytest.approx(1 / 4)
    assert "HR@5" not in metrics  # K = 4 < 5
    assert metrics["config"]["split"] == "val"
    # a configured K (num_beams) that the file does not satisfy is an error, not a smaller K
    cfg.write_text(f"seed: 0\ndata_dir: {data}\noutput_dir: {out}\nsplit: val\nnum_beams: 5\n")
    with pytest.raises(ValueError, match="exactly K=5"):
        main(["--config", str(cfg)])
