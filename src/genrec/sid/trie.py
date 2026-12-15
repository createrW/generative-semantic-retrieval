"""Prefix tree over the Semantic-ID table (the only trie implementation; used by infer and serve).

Depth `t` in 0..3 consumes level `t` (widths 256, 256, 256, 2).  Each depth is one dense
transition table, so a whole beam-search step is a tensor lookup:

    children[t]: LongTensor [n_nodes_t, width_t]
        entry = node id at depth t+1 (t < 3) or item_idx (t == 3); -1 = continuation not allowed.

Node ids are local to a depth; depth 0 has the single root node 0.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from genrec.sid.vocab import LEVEL_SIZES, NUM_LEVELS, validate_sid_table


class SIDTrie:
    def __init__(self, children: list[torch.Tensor], n_items: int) -> None:
        if len(children) != NUM_LEVELS:
            raise ValueError(f"expected {NUM_LEVELS} transition tables, got {len(children)}")
        for t, (table, width) in enumerate(zip(children, LEVEL_SIZES, strict=True)):
            if table.ndim != 2 or table.shape[1] != width or table.dtype != torch.long:
                raise ValueError(
                    f"children[{t}] must be a long tensor [n_nodes, {width}], "
                    f"got {tuple(table.shape)} {table.dtype}"
                )
        self.children = children
        self.n_items = int(n_items)

    @classmethod
    def from_sid(cls, sid: np.ndarray) -> SIDTrie:
        """sid: [N, 4] integer table with unique rows (validated by `validate_sid_table`)."""
        sid = np.asarray(sid)
        validate_sid_table(sid)
        if sid.shape[0] == 0:
            raise ValueError("cannot build a trie from an empty SID table")
        codes = sid.astype(np.int64)
        node = np.zeros(len(codes), dtype=np.int64)  # node id of every item's prefix at depth t
        tables: list[torch.Tensor] = []
        for t, width in enumerate(LEVEL_SIZES):
            n_nodes = int(node.max()) + 1
            table = np.full((n_nodes, width), -1, dtype=np.int64)
            if t < NUM_LEVELS - 1:
                keys = node * width + codes[:, t]
                uniq, inverse = np.unique(keys, return_inverse=True)
                table[uniq // width, uniq % width] = np.arange(len(uniq))
                node = inverse.reshape(-1).astype(np.int64)
            else:
                table[node, codes[:, t]] = np.arange(len(codes))
            tables.append(torch.from_numpy(table))
        return cls(tables, n_items=len(codes))

    def to(self, device: torch.device | str) -> SIDTrie:
        """Copy with every table on `device` (returns self when nothing moves)."""
        device = torch.device(device)
        if all(c.device == device for c in self.children):
            return self
        return SIDTrie([c.to(device) for c in self.children], self.n_items)

    @property
    def device(self) -> torch.device:
        return self.children[0].device

    def allowed_mask(self, depth: int, node_ids: torch.Tensor) -> torch.Tensor:
        """node_ids [M] (>= 0) -> bool [M, width_depth]: which codes may follow each node."""
        return self.children[depth][node_ids] >= 0

    def step(self, depth: int, node_ids: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """node_ids [M], codes [M] -> [M]: node id at depth + 1, or item_idx when depth == 3.

        -1 for a continuation the trie does not contain, and for node_ids < 0 (dead beams).
        """
        nxt = self.children[depth][node_ids.clamp(min=0), codes]
        return nxt.masked_fill(node_ids < 0, -1)

    def _walk(self, prefix: Sequence[int]) -> int:
        node = 0
        for t, code in enumerate(prefix):
            if not 0 <= int(code) < LEVEL_SIZES[t]:
                raise ValueError(f"prefix {list(prefix)}: code {code} outside level {t}")
            node = int(self.children[t][node, int(code)])
            if node < 0:
                raise ValueError(f"prefix {list(prefix)} is not in the trie")
        return node

    def allowed_codes(self, prefix: Sequence[int]) -> list[int]:
        """Python view: codes (not token ids) that may follow `prefix` (length 0..3)."""
        if len(prefix) >= NUM_LEVELS:
            raise ValueError(f"prefix of length {len(prefix)} is already a full SID")
        node = self._walk(prefix)
        return torch.nonzero(self.children[len(prefix)][node] >= 0).reshape(-1).tolist()

    def item_for_codes(self, codes: Sequence[int]) -> int:
        """item_idx of a full 4-code SID; raises ValueError when it is not in the trie."""
        if len(codes) != NUM_LEVELS:
            raise ValueError(f"expected {NUM_LEVELS} codes, got {list(codes)}")
        return self._walk(codes)
