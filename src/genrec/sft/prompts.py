"""The single prompt builder used by SFT, inference and serving.

Two layouts, selected by `style`:

plain (default, for the base Qwen2.5 checkpoint — ordinary text tokens carry the task framing)

    {SYSTEM_PROMPT}\\n\\n### History:\\n{h_1}...{h_T}\\n### Next item:\\n{target}{eos}

chatml (for Instruct checkpoints)

    <|im_start|>system\\n{SYSTEM_PROMPT}<|im_end|>\\n<|im_start|>user\\n{h_1}...{h_T}<|im_end|>\\n
    <|im_start|>assistant\\n{target}<|im_end|>

SID tokens are looked up from a precomputed id table, so no tokenizer call happens per sample;
the piecewise ids equal the whole-string encoding because every boundary is an added token.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
SYSTEM_PROMPT = (
    "You are a recommender system. Below is a user's interaction history in chronological order, "
    "where every item is written as a semantic ID. Predict the semantic ID of the next item."
)
STYLES = ("plain", "chatml")


class PromptBuilder:
    def __init__(
        self,
        tokenizer,
        sid_token_ids: np.ndarray,
        max_history: int = 20,
        system_prompt: str = SYSTEM_PROMPT,
        style: str = "plain",
    ) -> None:
        """sid_token_ids: [N, 4] int64 from `sid_to_token_ids`. Head and tail are tokenized once."""
        sid_token_ids = np.asarray(sid_token_ids)
        if sid_token_ids.ndim != 2 or sid_token_ids.shape[1] != 4:
            raise ValueError(f"sid_token_ids must be [N, 4], got {sid_token_ids.shape}")
        if max_history < 1:
            raise ValueError(f"max_history must be >= 1, got {max_history}")
        if style not in STYLES:
            raise ValueError(f"style must be one of {STYLES}, got {style!r}")
        self.tokenizer = tokenizer
        self.sid_token_ids = sid_token_ids.astype(np.int64)
        self.max_history = max_history
        self.system_prompt = system_prompt
        self.style = style
        self.n_items = int(sid_token_ids.shape[0])

        def enc(text: str) -> list[int]:
            return [int(i) for i in tokenizer(text, add_special_tokens=False)["input_ids"]]

        if style == "chatml":
            end_ids = enc(IM_END)
            if len(end_ids) != 1 or end_ids[0] == getattr(tokenizer, "unk_token_id", None):
                raise ValueError(f"{IM_END} must be a single known token, got ids {end_ids}")
            self.eos_token: str = IM_END
            self.eos_id: int = end_ids[0]
            self._head_text = f"{IM_START}system\n{system_prompt}{IM_END}\n{IM_START}user\n"
            self._tail_text = f"{IM_END}\n{IM_START}assistant\n"
        else:
            eos_token = getattr(tokenizer, "eos_token", None)
            eos_id = getattr(tokenizer, "eos_token_id", None)
            if eos_token is None or eos_id is None:
                raise ValueError("plain prompt style needs a tokenizer with an eos token")
            if enc(eos_token) != [int(eos_id)]:
                raise ValueError(f"eos token {eos_token!r} must encode to the single id {eos_id}")
            self.eos_token = eos_token
            self.eos_id = int(eos_id)
            self._head_text = f"{system_prompt}\n\n### History:\n"
            self._tail_text = "\n### Next item:\n"

        self.head_ids: list[int] = enc(self._head_text)
        self.tail_ids: list[int] = enc(self._tail_text)

    def _check_item(self, item: int) -> int:
        item = int(item)
        if not 0 <= item < self.n_items:
            raise ValueError(f"item index {item} outside [0, {self.n_items})")
        return item

    def prompt_ids(self, history: Sequence[int]) -> list[int]:
        """head + 4 ids per item of history[-max_history:] + tail."""
        if len(history) == 0:
            raise ValueError("history must not be empty")
        ids = list(self.head_ids)
        for item in history[-self.max_history :]:
            ids.extend(self.sid_token_ids[self._check_item(item)].tolist())
        ids.extend(self.tail_ids)
        return ids

    def target_ids(self, target: int) -> list[int]:
        """The 4 SID ids of the target followed by the end-of-sequence id."""
        return [*self.sid_token_ids[self._check_item(target)].tolist(), self.eos_id]

    def render(self, history: Sequence[int], target: int | None = None) -> str:
        """Human-readable text of the prompt (and target) for previews; not used for training."""
        if len(history) == 0:
            raise ValueError("history must not be empty")

        def sid_text(item: int) -> str:
            row = self.sid_token_ids[self._check_item(item)].tolist()
            return "".join(self.tokenizer.convert_ids_to_tokens(row))

        body = "".join(sid_text(i) for i in history[-self.max_history :])
        text = f"{self._head_text}{body}{self._tail_text}"
        if target is not None:
            text += f"{sid_text(target)}{self.eos_token}"
        return text


def build_prompt_builder(tokenizer, sid_token_ids: np.ndarray, meta: Mapping) -> PromptBuilder:
    """Build the PromptBuilder described by run metadata (`genrec_meta.json`).

    Training, diagnostics, inference and serving all go through this function, so the prompt
    used at inference time is exactly the one used in training. Keys: `prompt_style`,
    `max_history`, `system_prompt` (None or absent = the default SYSTEM_PROMPT).
    """
    system_prompt = meta.get("system_prompt")
    return PromptBuilder(
        tokenizer,
        sid_token_ids,
        max_history=int(meta.get("max_history", 20)),
        system_prompt=SYSTEM_PROMPT if system_prompt is None else str(system_prompt),
        style=str(meta.get("prompt_style", "plain")),
    )
