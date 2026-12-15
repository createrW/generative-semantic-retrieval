import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from genrec.sid.conflict import (
    find_collision_groups,
    greedy_round,
    resolve_conflicts,
    sinkhorn_plan,
)
from genrec.sid.vocab import validate_sid_table

KW = {"sinkhorn_eps": 0.003, "sinkhorn_iters": 100, "tolerance_rank": 3, "num_disambig": 2}
LINE = np.arange(6, dtype=np.float64)[:, None]  # codebook on a line: code k sits at k


def _resolve(codes, res, book=LINE, **over):
    return resolve_conflicts(
        np.asarray(codes), np.asarray(res, dtype=np.float64)[:, None], book, **{**KW, **over}
    )


def test_find_collision_groups():
    codes = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1], [2, 2, 2], [0, 0, 0]])
    groups = find_collision_groups(codes)
    assert [g.tolist() for g in groups] == [[0, 2, 5], [1, 3]]
    assert find_collision_groups(np.array([[0, 0, 0], [0, 0, 1]])) == []


def test_sinkhorn_marginals():
    rng = np.random.default_rng(0)
    cost = rng.random((7, 11))
    a = np.concatenate([np.ones(6), [5.0]])
    b = np.concatenate([np.ones(10), [1.0]]) * 1.0
    b = b * (a.sum() / b.sum())
    plan = sinkhorn_plan(cost, a, b, eps=0.1, n_iters=2000)
    assert plan.shape == (7, 11) and (plan >= 0).all()
    np.testing.assert_allclose(plan.sum(1), a, rtol=1e-4)
    np.testing.assert_allclose(plan.sum(0), b, rtol=1e-4)


def test_sinkhorn_stable_at_small_eps():
    rng = np.random.default_rng(1)
    cost = rng.random((9, 9)) * 2 - 1  # centred cost range as in LC-Rec
    plan = sinkhorn_plan(cost, np.ones(9), np.ones(9), eps=0.003, n_iters=100)
    assert np.isfinite(plan).all()
    np.testing.assert_allclose(plan.sum(0), 1.0, rtol=1e-9)  # exact after the column sweep
    assert abs(plan.sum() - 9.0) < 1e-6


def test_sinkhorn_rejects_bad_input():
    with pytest.raises(ValueError, match="mass mismatch"):
        sinkhorn_plan(np.zeros((2, 2)), np.ones(2), np.ones(2) * 2, 0.1, 10)
    with pytest.raises(ValueError, match="finite"):
        sinkhorn_plan(np.full((2, 2), np.inf), np.ones(2), np.ones(2), 0.1, 10)


@pytest.mark.parametrize("seed", range(8))
def test_rounded_sinkhorn_close_to_hungarian(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 13))
    cost = rng.random((n, n))
    plan = sinkhorn_plan(cost, np.ones(n), np.ones(n), eps=0.003, n_iters=1000)
    pick = greedy_round(plan, np.ones((n, n), dtype=bool), np.zeros(n))
    assert (pick >= 0).all() and len(set(pick.tolist())) == n
    got = cost[np.arange(n), pick].sum()
    r, c = linear_sum_assignment(cost)
    assert got <= 1.05 * cost[r, c].sum()


def test_case_a_admissible_free_code_moves_mover():
    # items 0,1 collide in leaf 2; item 1 is nearest to the free code 3
    sid, rep = _resolve([[0, 0, 2], [0, 0, 2]], [2.0, 2.9])
    assert sid.dtype == np.int16 and sid.shape == (2, 4)
    assert sid[0].tolist() == [0, 0, 2, 0]  # keeper never moves
    assert sid[1].tolist() == [0, 0, 3, 0]
    validate_sid_table(sid)
    assert rep["n_moved_sinkhorn"] == 1 and rep["n_force_moved"] == 0
    assert rep["n_disambig_1"] == 0 and rep["n_collisions_after"] == 0
    assert rep["n_items_in_collisions_before"] == 2 and rep["n_collision_groups_before"] == 1
    assert rep["mean_cost_after_moved"] < rep["mean_cost_before_moved"] + 1.0


def test_case_a_does_not_take_codes_occupied_by_other_items_of_the_prefix():
    # code 3 is taken by a third item of the same prefix: the mover must go elsewhere (or stay)
    sid, _ = _resolve([[0, 0, 2], [0, 0, 2], [0, 0, 3]], [2.0, 2.9, 3.0])
    assert sid[2].tolist() == [0, 0, 3, 0]
    assert sid[1, 2] != 3
    validate_sid_table(sid)


def test_case_b_no_admissible_free_code_keeps_shared_leaf_with_d1():
    # item 1 is closest to its own (occupied) code 2 and only 1 neighbour is admissible
    sid, rep = _resolve([[0, 0, 2], [0, 0, 2]], [2.0, 2.2], tolerance_rank=1)
    assert sid[0].tolist() == [0, 0, 2, 0]
    assert sid[1].tolist() == [0, 0, 2, 1]
    assert rep["n_moved_sinkhorn"] == 0 and rep["n_disambig_1"] == 1
    assert rep["n_collisions_after"] == 0


def test_case_c_three_items_nothing_admissible():
    sid, rep = _resolve([[0, 0, 2]] * 3, [2.0, 2.2, 2.4], tolerance_rank=1)
    assert sid[0].tolist() == [0, 0, 2, 0]
    assert sid[1].tolist() == [0, 0, 2, 1]
    assert sid[2, 3] == 0 and sid[2, 2] != 2  # force-moved to the nearest free code (3)
    assert sid[2, 2] == 3
    assert rep["n_force_moved"] == 1 and rep["n_moved_sinkhorn"] == 0
    validate_sid_table(sid)


def test_case_e_no_free_code_and_overfull_leaf_raises():
    book = np.arange(3, dtype=np.float64)[:, None]
    codes = [[0, 0, 0]] * 3 + [[0, 0, 1], [0, 0, 2]]
    with pytest.raises(RuntimeError, match=r"prefix \(0, 0\).*no free level-3 code"):
        _resolve(codes, [0.0, 0.1, 0.2, 1.0, 2.0], book=book)


def test_no_collisions_is_identity():
    codes = np.array([[0, 0, 0], [0, 0, 1], [1, 2, 3]])
    sid, rep = _resolve(codes, [0.0, 1.0, 3.0])
    assert sid[:, :3].tolist() == codes.tolist() and (sid[:, 3] == 0).all()
    assert rep["n_collision_groups_before"] == 0 and rep["max_group_before"] == 0
    assert rep["mean_cost_before_moved"] == 0.0


def test_bad_inputs():
    with pytest.raises(ValueError, match="level-3 codes"):
        _resolve([[0, 0, 9]], [0.0])
    with pytest.raises(ValueError, match="shape"):
        resolve_conflicts(np.zeros((2, 4), dtype=int), np.zeros((2, 1)), LINE, **KW)


@pytest.mark.parametrize("tolerance_rank", [32, 2])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_property_random_heavy_collisions(seed, tolerance_rank):
    rng = np.random.default_rng(seed)
    n, k, d = 600, 256, 8
    book = rng.normal(size=(k, d))
    codes = np.column_stack([rng.integers(0, 3, n), rng.integers(0, 3, n), rng.integers(0, 24, n)])
    res = book[codes[:, 2]] + 0.3 * rng.normal(size=(n, d))
    groups = find_collision_groups(codes)
    assert sum(len(g) for g in groups) > n // 2  # the case is genuinely collision-heavy
    sid, rep = resolve_conflicts(
        codes,
        res,
        book,
        sinkhorn_eps=0.003,
        sinkhorn_iters=100,
        tolerance_rank=tolerance_rank,
        num_disambig=2,
    )
    validate_sid_table(sid)
    assert rep["n_collisions_after"] == 0
    in_collision = np.zeros(n, dtype=bool)
    for g in groups:
        in_collision[g] = True
    assert (sid[~in_collision, :3] == codes[~in_collision]).all()
    assert (sid[~in_collision, 3] == 0).all()
    # the keeper of every collision group (nearest to its code) never moves
    for g in groups:
        keeper = g[np.argmin(((res[g] - book[codes[g, 2]]) ** 2).sum(1))]
        assert sid[keeper, :3].tolist() == codes[keeper].tolist() and sid[keeper, 3] == 0
    # prefixes are never changed and d < 2
    assert (sid[:, :2] == codes[:, :2]).all() and sid[:, 3].max() <= 1
    assert rep["n_moved_sinkhorn"] + rep["n_force_moved"] > 0
    assert rep["mean_cost_after_moved"] >= 0.0


def _hungarian_cost(res, book, free, tol):
    """Optimal total cost of the 'move to an admissible free code or stay' problem."""
    d = ((res[:, None, :] - book[None]) ** 2).sum(2)
    kth = np.sort(d, axis=1)[:, tol - 1]
    df = d[:, free]
    stay = np.tile(kth[:, None], (1, len(res)))  # one private stay column per mover
    full = np.concatenate([np.where(df <= kth[:, None], df, 1e6), stay], axis=1)
    r, c = linear_sum_assignment(full)
    return full[r, c].sum(), d, kth


@pytest.mark.parametrize("m,f", [(3, 200), (40, 100), (100, 150), (20, 30)])
def test_sinkhorn_reassign_close_to_exact_assignment(m, f):
    from genrec.sid.conflict import _sinkhorn_reassign

    rng = np.random.default_rng(m * 1000 + f)
    book = rng.normal(size=(256, 8))
    res = book[0] + 0.3 * rng.normal(size=(m, 8))
    free = np.sort(rng.choice(np.arange(1, 256), f, replace=False))
    pick = _sinkhorn_reassign(res, book, free, 0.003, 100, 32)
    best, d, kth = _hungarian_cost(res, book, free, 32)
    got = sum(d[i, free[p]] if p >= 0 else kth[i] for i, p in enumerate(pick))
    moved = pick[pick >= 0]
    assert len(set(moved.tolist())) == len(moved)  # injective
    assert all(d[i, free[p]] <= kth[i] for i, p in enumerate(pick) if p >= 0)  # admissible
    assert got <= 1.05 * best


@pytest.mark.parametrize("tolerance_rank", [1, 4, 32])
def test_stress_3000_items_in_few_prefixes(tolerance_rank):
    rng = np.random.default_rng(7)
    n, k, d = 3000, 256, 8
    book = rng.normal(size=(k, d))
    leaf = rng.integers(0, 40, n)
    codes = np.column_stack([rng.integers(0, 4, n), rng.integers(0, 4, n), leaf])
    res = book[leaf] + 0.3 * rng.normal(size=(n, d))
    codes[:, 2] = ((res[:, None, :] - book[None]) ** 2).sum(2).argmin(1)  # true nearest codes
    groups = find_collision_groups(codes)
    in_coll = np.zeros(n, dtype=bool)
    for g in groups:
        in_coll[g] = True
    sid, rep = resolve_conflicts(
        codes,
        res,
        book,
        sinkhorn_eps=0.003,
        sinkhorn_iters=100,
        tolerance_rank=tolerance_rank,
        num_disambig=2,
    )
    validate_sid_table(sid)
    assert sid.dtype == np.int16 and rep["n_collisions_after"] == 0
    assert (sid[~in_coll, :3] == codes[~in_coll]).all() and (sid[~in_coll, 3] == 0).all()
    assert (sid[:, :2] == codes[:, :2]).all()
    own = ((res - book[codes[:, 2]]) ** 2).sum(1)
    for g in groups:  # keepers never move
        kp = g[np.argmin(own[g])]
        assert sid[kp, 2] == codes[kp, 2] and sid[kp, 3] == 0
    changed = sid[:, 2] != codes[:, 2]
    assert changed.sum() == rep["n_moved_sinkhorn"] + rep["n_force_moved"]
    # items that share a leaf (d = 1) keep their own code
    assert (sid[sid[:, 3] == 1, 2] == codes[sid[:, 3] == 1, 2]).all()
    # tolerance: only force-moved items may sit outside their `tolerance_rank` nearest codewords
    dall = ((res[:, None, :] - book[None]) ** 2).sum(2)
    kth = np.sort(dall, axis=1)[:, tolerance_rank - 1]
    outside = changed & (dall[np.arange(n), sid[:, 2]] > kth + 1e-9)
    assert outside.sum() <= rep["n_force_moved"]
    if tolerance_rank == 1:  # nothing but the own code is admissible
        assert rep["n_moved_sinkhorn"] == 0 and rep["n_force_moved"] > 0
    else:
        assert rep["n_moved_sinkhorn"] > 0
    assert rep["mean_cost_increase_moved"] > 0
    assert rep["n_disambig_1"] == int((sid[:, 3] > 0).sum())


def test_overfull_prefix_raises_in_random_data():
    rng = np.random.default_rng(0)
    n = 600  # one prefix cannot hold 600 items in 256 leaves x 2 slots
    book = rng.normal(size=(256, 4))
    codes = np.column_stack([np.zeros(n, int), np.zeros(n, int), rng.integers(0, 256, n)])
    res = book[codes[:, 2]] + 0.1 * rng.normal(size=(n, 4))
    with pytest.raises(RuntimeError, match="no free level-3 code"):
        resolve_conflicts(
            codes,
            res,
            book,
            sinkhorn_eps=0.003,
            sinkhorn_iters=50,
            tolerance_rank=32,
            num_disambig=2,
        )
