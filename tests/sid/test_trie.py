import numpy as np
import pytest
import torch

from genrec.sid.trie import SIDTrie
from genrec.sid.vocab import LEVEL_SIZES


def random_sid(n: int, seed: int, n_first: int = 12, n_second: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows: set[tuple[int, int, int, int]] = set()
    while len(rows) < n:
        rows.add(
            (
                int(rng.integers(n_first)),
                int(rng.integers(n_second)),
                int(rng.integers(256)),
                int(rng.integers(2)),
            )
        )
    sid = np.array(sorted(rows), dtype=np.int16)
    return sid[rng.permutation(n)]


def python_trie(sid: np.ndarray) -> dict:
    root: dict = {}
    for item, row in enumerate(sid.tolist()):
        node = root
        for code in row[:-1]:
            node = node.setdefault(code, {})
        node[row[-1]] = item
    return root


def test_allowed_mask_matches_dict_trie_on_random_prefixes():
    sid = random_sid(500, seed=0)
    trie = SIDTrie.from_sid(sid)
    ref = python_trie(sid)
    rng = np.random.default_rng(1)
    for depth in range(4):
        prefixes = {tuple(int(c) for c in row[:depth]) for row in sid}
        for prefix in list(prefixes)[:50]:
            node = ref
            node_id = 0
            for t, c in enumerate(prefix):
                node = node[c]
                node_id = int(trie.step(t, torch.tensor([node_id]), torch.tensor([c]))[0])
            mask = trie.allowed_mask(depth, torch.tensor([node_id]))[0]
            assert mask.shape == (LEVEL_SIZES[depth],)
            assert sorted(torch.nonzero(mask).reshape(-1).tolist()) == sorted(node.keys())
            assert trie.allowed_codes(prefix) == sorted(node.keys())
    # a prefix that is not in the trie must be rejected by the Python view (first code >= 12)
    with pytest.raises(ValueError, match="not in the trie"):
        trie.item_for_codes((int(rng.integers(200, 256)), 0, 0, 0))


def test_every_item_is_reachable_and_last_step_returns_item_idx():
    sid = random_sid(300, seed=2)
    trie = SIDTrie.from_sid(sid)
    codes = torch.from_numpy(sid.astype(np.int64))
    node = torch.zeros(len(sid), dtype=torch.long)
    for depth in range(4):
        assert trie.allowed_mask(depth, node)[torch.arange(len(sid)), codes[:, depth]].all()
        node = trie.step(depth, node, codes[:, depth])
    assert torch.equal(node, torch.arange(len(sid)))
    for item in (0, 17, 299):
        assert trie.item_for_codes(sid[item].tolist()) == item


def test_disallowed_step_and_dead_nodes_return_minus_one():
    sid = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [1, 2, 3, 0]], dtype=np.int16)
    trie = SIDTrie.from_sid(sid)
    assert trie.step(0, torch.tensor([0, 0]), torch.tensor([0, 5])).tolist() == [0, -1]
    assert trie.step(0, torch.tensor([-1]), torch.tensor([0])).tolist() == [-1]
    assert trie.allowed_codes([]) == [0, 1]
    assert trie.allowed_codes([0, 0, 0]) == [0, 1]
    with pytest.raises(ValueError):
        trie.allowed_codes([0, 0, 0, 0])


def test_rejects_duplicate_rows_and_moves_between_devices():
    with pytest.raises(ValueError):
        SIDTrie.from_sid(np.array([[0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int16))
    trie = SIDTrie.from_sid(random_sid(20, seed=3))
    assert trie.to("cpu") is trie
    assert trie.n_items == 20
    assert [c.shape[1] for c in trie.children] == list(LEVEL_SIZES)
