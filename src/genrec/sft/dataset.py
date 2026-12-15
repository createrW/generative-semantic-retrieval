"""Torch dataset and collator for next-item SFT.

Samples are built from id lists (no tokenizer call per sample). Training batches are
**left-padded**, so the 5 target tokens (4 SID tokens + eos) are always the last 5 positions of
every row and the trainer only needs the logits of the last 6 positions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from genrec.sft.prompts import PromptBuilder

N_TARGET = 5  # 4 SID tokens + end-of-sequence
IGNORE_INDEX = -100


def load_sft_table(data_dir: str | Path, split: str) -> pd.DataFrame:
    """Read sft/<split>.parquet and check its schema."""
    path = Path(data_dir) / "sft" / f"{split}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run genrec.sft.build_dataset first")
    table = pd.read_parquet(path)
    missing = {"user_idx", "history", "target"} - set(table.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if len(table) == 0:
        raise ValueError(f"{path}: table is empty")
    return table.reset_index(drop=True)


class NextItemDataset(Dataset):
    """One (history, target) row -> token ids.

    `__getitem__` returns {"input_ids": prompt_ids + target_ids, "labels": -100 on the prompt and
    the target ids elsewhere}; with `with_target=False` only {"input_ids": prompt_ids}.
    """

    def __init__(self, table: pd.DataFrame, builder: PromptBuilder, with_target: bool = True):
        self.histories = [np.asarray(h) for h in table["history"]]
        self.targets = table["target"].to_numpy()
        self.users = table["user_idx"].to_numpy()
        self.builder = builder
        self.with_target = with_target

    def __len__(self) -> int:
        return len(self.histories)

    def sample_lengths(self) -> np.ndarray:
        """Token count of every sample exactly as `__getitem__` returns it (int32).

        The prompt length depends only on the number of history items actually used (every item is
        4 SID tokens), so one prompt is built per distinct count; the mapping is verified against
        `__getitem__` on a few real rows so that a future prompt change cannot break it silently.
        """
        used = np.minimum([len(h) for h in self.histories], self.builder.max_history)
        extra = N_TARGET if self.with_target else 0
        length_of: dict[int, int] = {}
        first_row: dict[int, int] = {}
        for row, count in enumerate(used.tolist()):
            first_row.setdefault(count, row)
        for count, row in first_row.items():
            length_of[count] = len(self.builder.prompt_ids(self.histories[row].tolist())) + extra
        lengths = np.array([length_of[c] for c in used.tolist()], dtype=np.int32)
        for row in np.unique(np.linspace(0, len(self) - 1, num=min(len(self), 8)).astype(int)):
            actual = len(self[int(row)]["input_ids"])
            if actual != lengths[row]:
                raise AssertionError(f"sample {row}: length {actual} != computed {lengths[row]}")
        return lengths

    def __getitem__(self, i: int) -> dict:
        prompt = self.builder.prompt_ids(self.histories[i].tolist())
        if not self.with_target:
            return {"input_ids": prompt}
        target = self.builder.target_ids(int(self.targets[i]))
        return {
            "input_ids": prompt + target,
            "labels": [IGNORE_INDEX] * len(prompt) + target,
        }


def collate_train(batch: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    """Left-pad a batch of `with_target=True` samples.

    Returns input_ids / attention_mask / position_ids / labels [B, T] (labels are -100 on prompt
    and padding) and targets [B, N_TARGET] (the last N_TARGET input ids of every row).
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0).
    """
    lengths = [len(s["input_ids"]) for s in batch]
    width = max(lengths)
    n = len(batch)
    input_ids = torch.full((n, width), pad_id, dtype=torch.long)
    labels = torch.full((n, width), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((n, width), dtype=torch.long)
    for row, sample in enumerate(batch):
        length = lengths[row]
        input_ids[row, width - length :] = torch.tensor(sample["input_ids"], dtype=torch.long)
        labels[row, width - length :] = torch.tensor(sample["labels"], dtype=torch.long)
        attention_mask[row, width - length :] = 1
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    targets = input_ids[:, -N_TARGET:].clone()
    if not torch.equal(labels[:, -N_TARGET:], targets):
        raise ValueError("labels do not end with the 5 target tokens of every row")
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "labels": labels,
        "targets": targets,
    }
