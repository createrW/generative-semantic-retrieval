"""Build the SFT sample tables (`python -m genrec.sft.build_dataset`).

Reads processed/sequences.parquet, writes sft/{train,val,test}.parquet and sft/stats.json.
All split logic comes from `genrec.data.splits`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from genrec.common.config import config_to_dict, load_config
from genrec.common.io import save_json
from genrec.common.logging import get_logger
from genrec.data.splits import eval_sample, iter_train_samples, load_sequences

log = get_logger(__name__)

SPLITS = ("train", "val", "test")
SCHEMA = pa.schema(
    [
        ("user_idx", pa.int32()),
        ("history", pa.list_(pa.int32())),
        ("target", pa.int32()),
    ]
)


def _frame(users: list[int], histories: list[list[int]], targets: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_idx": np.asarray(users, dtype=np.int32),
            "history": [np.asarray(h, dtype=np.int32) for h in histories],
            "target": np.asarray(targets, dtype=np.int32),
        }
    )


def build_sft_tables(sequences: Sequence[np.ndarray], max_history: int) -> dict[str, pd.DataFrame]:
    """sequences[u] = chronological item ids of user u -> {"train", "val", "test"} tables.

    Columns: user_idx int32, history list<int32> (oldest first, at most max_history items),
    target int32. Train rows are ordered by (user, position).
    """
    rows: dict[str, tuple[list[int], list[list[int]], list[int]]] = {
        s: ([], [], []) for s in SPLITS
    }
    for user, seq in enumerate(sequences):
        for history, target in iter_train_samples(seq, max_history):
            rows["train"][0].append(user)
            rows["train"][1].append(history)
            rows["train"][2].append(target)
        for split in ("val", "test"):
            history, target = eval_sample(seq, split, max_history)
            rows[split][0].append(user)
            rows[split][1].append(history)
            rows[split][2].append(target)
    return {split: _frame(*rows[split]) for split in SPLITS}


def _stats(tables: dict[str, pd.DataFrame], max_history: int) -> dict:
    out: dict = {"max_history": max_history, "n_samples": {}, "history_length_histogram": {}}
    for split, table in tables.items():
        out["n_samples"][split] = int(len(table))
        lengths = Counter(len(h) for h in table["history"])
        out["history_length_histogram"][split] = {str(k): int(lengths[k]) for k in sorted(lengths)}
    return out


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, table in tables.items():
        pq.write_table(
            pa.Table.from_pandas(table, schema=SCHEMA, preserve_index=False),
            out_dir / f"{split}.parquet",
            compression="zstd",
        )


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config(argv, description="Build SFT train/val/test sample tables")
    data_dir = Path(cfg.data_dir)
    max_history = int(cfg.data.max_history)
    sequences = load_sequences(data_dir / "processed" / "sequences.parquet")
    tables = build_sft_tables(sequences, max_history)
    n_interactions = int(sum(len(s) for s in sequences))
    n_users = len(sequences)
    if len(tables["train"]) != n_interactions - 3 * n_users:
        raise ValueError(
            f"train samples {len(tables['train'])} != n_interactions - 3*U = "
            f"{n_interactions - 3 * n_users}"
        )
    write_tables(tables, data_dir / "sft")
    stats = _stats(tables, max_history)
    stats.update(n_users=n_users, n_interactions=n_interactions, config=config_to_dict(cfg))
    save_json(stats, data_dir / "sft" / "stats.json")
    log.info("wrote SFT tables to %s: %s", data_dir / "sft", stats["n_samples"])


if __name__ == "__main__":
    main()
