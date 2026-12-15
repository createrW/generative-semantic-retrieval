"""Conflict handling for RQ-VAE codes: Sinkhorn re-assignment inside a prefix + disambiguation.

Zero-collision SIDs are produced in three steps (see the task design.md):
1. the best-fitting item of every colliding leaf `(a, b, c)` stays,
2. the others are moved to *free* level-3 codes of the same `(a, b)` prefix by an entropic
   optimal-transport plan (log-domain Sinkhorn-Knopp, LC-Rec style centred costs) restricted to
   codes among their `tolerance_rank` nearest codewords,
3. the rest share the leaf with the keeper and receive the disambiguation token `d = 1`; a leaf
   holds at most `num_disambig` items, extras are force-moved to the nearest free code.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def find_collision_groups(codes: np.ndarray) -> list[np.ndarray]:
    """codes [N, L] int -> arrays of item indices (ascending) sharing a full code, size >= 2,
    ordered by their first item."""
    codes = np.asarray(codes)
    if codes.ndim != 2:
        raise ValueError(f"codes must have shape [N, L], got {codes.shape}")
    _, inverse, counts = np.unique(
        codes.astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    order = np.argsort(inverse.reshape(-1), kind="stable")
    groups = np.split(order, np.cumsum(counts)[:-1])
    return sorted((g for g, c in zip(groups, counts, strict=True) if c > 1), key=lambda g: g[0])


def sinkhorn_plan(
    cost: np.ndarray, row_mass: np.ndarray, col_mass: np.ndarray, eps: float, n_iters: int
) -> np.ndarray:
    """Log-domain Sinkhorn-Knopp in float64.

    cost [R, C] finite, row_mass [R] > 0, col_mass [C] > 0 with equal sums. Returns the plan
    [R, C] = diag(u) exp(-cost / eps) diag(v) after `n_iters` alternating scalings (the column
    marginals are exact after the last sweep, the row marginals converge with n_iters).
    """
    cost = np.asarray(cost, dtype=np.float64)
    a = np.asarray(row_mass, dtype=np.float64)
    b = np.asarray(col_mass, dtype=np.float64)
    if cost.ndim != 2 or a.shape != (cost.shape[0],) or b.shape != (cost.shape[1],):
        raise ValueError(f"shape mismatch: cost {cost.shape}, rows {a.shape}, cols {b.shape}")
    if not np.isfinite(cost).all():
        raise ValueError("cost must be finite")
    if (a <= 0).any() or (b <= 0).any():
        raise ValueError("masses must be positive")
    if not np.isclose(a.sum(), b.sum(), rtol=1e-6):
        raise ValueError(f"mass mismatch: rows sum to {a.sum()}, columns to {b.sum()}")
    if eps <= 0 or n_iters < 1:
        raise ValueError(f"need eps > 0 and n_iters >= 1, got eps={eps}, n_iters={n_iters}")
    log_k = -cost / eps
    log_a, log_b = np.log(a), np.log(b)
    log_v = np.zeros(cost.shape[1])
    log_u = np.zeros(cost.shape[0])
    for _ in range(n_iters):
        log_u = log_a - logsumexp(log_k + log_v[None, :], axis=1)
        log_v = log_b - logsumexp(log_k + log_u[:, None], axis=0)
    return np.exp(log_k + log_u[:, None] + log_v[None, :])


def greedy_round(plan: np.ndarray, admissible: np.ndarray, stay_mass: np.ndarray) -> np.ndarray:
    """Round a [M, F] mover-by-free-code plan to an injective assignment.

    Entries are visited by descending mass; an entry is taken when it is admissible, its mover
    is unassigned, its code is untaken and its mass exceeds the mover's `stay_mass`. Returns
    [M] int: the chosen column per mover, -1 for movers that stay.
    """
    m, f = plan.shape
    assigned = np.full(m, -1, dtype=np.int64)
    taken = np.zeros(f, dtype=bool)
    left = min(m, f)
    for flat in np.argsort(-plan, axis=None, kind="stable"):
        if left == 0:
            break
        i, j = divmod(int(flat), f)
        if assigned[i] >= 0 or taken[j] or not admissible[i, j] or plan[i, j] <= stay_mass[i]:
            continue
        assigned[i] = j
        taken[j] = True
        left -= 1
    return assigned


def _sq_dist(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """x [n, d], c [k, d] -> [n, k] squared distances (float64)."""
    d2 = (x * x).sum(1)[:, None] - 2.0 * (x @ c.T) + (c * c).sum(1)[None, :]
    return np.maximum(d2, 0.0)


def _centre_costs(cost: np.ndarray) -> np.ndarray:
    """Affine map of the whole matrix to about [-1, 1] (LC-Rec `center_distance_for_constraint`)."""
    lo, hi = cost.min(), cost.max()
    middle = (hi + lo) / 2.0
    amplitude = hi - middle + 1e-5
    return (cost - middle) / amplitude


def _sinkhorn_reassign(
    res: np.ndarray,
    book: np.ndarray,
    free: np.ndarray,
    eps: float,
    n_iters: int,
    tolerance_rank: int,
) -> np.ndarray:
    """Choose a free level-3 code for each mover. res [M, d], book [K, d], free [F] code ids.

    Rows: M movers (mass 1) + a zero-cost dummy row (mass F) absorbing unused capacity.
    Columns: F free codes (capacity 1) + a "stay" column (mass M) whose cost for a mover is its
    distance to its `tolerance_rank`-th nearest codeword. Returns [M] positions into `free`,
    -1 for movers that stay.
    """
    m, f = len(res), len(free)
    d_all = _sq_dist(res, book)
    rank = min(tolerance_rank, book.shape[0])
    kth = np.partition(d_all, rank - 1, axis=1)[:, rank - 1]
    d_free = d_all[:, free]
    admissible = d_free <= kth[:, None]
    if not admissible.any():
        return np.full(m, -1, dtype=np.int64)
    finite_max = max(float(d_free[admissible].max()), float(kth.max()))
    big = 2.0 * finite_max if finite_max > 0 else 1.0
    cost = np.zeros((m + 1, f + 1))
    cost[:m, :f] = np.where(admissible, d_free, big)
    cost[:m, f] = kth
    plan = sinkhorn_plan(
        _centre_costs(cost),
        np.concatenate([np.ones(m), [float(f)]]),
        np.concatenate([np.ones(f), [float(m)]]),
        eps,
        n_iters,
    )
    return greedy_round(plan[:m, :f], admissible, plan[:m, f])


def resolve_conflicts(
    codes: np.ndarray,
    residual: np.ndarray,
    codebook: np.ndarray,
    *,
    sinkhorn_eps: float,
    sinkhorn_iters: int,
    tolerance_rank: int,
    num_disambig: int,
) -> tuple[np.ndarray, dict]:
    """Turn raw 3-level codes into unique 4-token SIDs.

    codes [N, 3] int, residual [N, d] (entering level 3), codebook [K, d] (level 3).
    Returns (sid [N, 4] int16 with sid[:, 3] = d, report dict). Raises RuntimeError if a prefix
    has no free level-3 code left for an item that must be moved.
    """
    codes = np.asarray(codes).astype(np.int64)
    res = np.asarray(residual, dtype=np.float64)
    book = np.asarray(codebook, dtype=np.float64)
    n = len(codes)
    if codes.ndim != 2 or codes.shape[1] != 3:
        raise ValueError(f"codes must have shape [N, 3], got {codes.shape}")
    if book.ndim != 2 or res.shape != (n, book.shape[1]):
        raise ValueError(f"residual {res.shape} / codebook {book.shape} do not match codes {n}")
    n_codes = book.shape[0]
    if n and (codes[:, 2].min() < 0 or codes[:, 2].max() >= n_codes):
        raise ValueError(f"level-3 codes must lie in [0, {n_codes})")
    if num_disambig < 1 or tolerance_rank < 1:
        raise ValueError("num_disambig and tolerance_rank must be >= 1")

    own_cost = ((res - book[codes[:, 2]]) ** 2).sum(1)
    groups = find_collision_groups(codes)

    _, prefix_id, prefix_counts = np.unique(
        codes[:, :2], axis=0, return_inverse=True, return_counts=True
    )
    prefix_id = prefix_id.reshape(-1)
    order = np.argsort(prefix_id, kind="stable")
    offsets = np.concatenate([[0], np.cumsum(prefix_counts)])

    def members(p: int) -> np.ndarray:
        return order[offsets[p] : offsets[p + 1]]

    new_c = codes[:, 2].copy()
    moved_sinkhorn = np.zeros(n, dtype=bool)
    force_moved = np.zeros(n, dtype=bool)

    # Step 1-3: per prefix, keepers stay, movers go through the Sinkhorn re-assignment.
    movers_by_prefix: dict[int, list[int]] = {}
    for g in groups:
        keeper = g[int(np.argmin(own_cost[g]))]
        movers_by_prefix.setdefault(int(prefix_id[g[0]]), []).extend(
            int(i) for i in g if i != keeper
        )
    for p in sorted(movers_by_prefix):
        movers = np.asarray(sorted(movers_by_prefix[p]), dtype=np.int64)
        free = np.setdiff1d(np.arange(n_codes), new_c[members(p)])
        if not len(free):
            continue
        chosen = _sinkhorn_reassign(
            res[movers], book, free, sinkhorn_eps, sinkhorn_iters, tolerance_rank
        )
        for item, pos in zip(movers, chosen, strict=True):
            if pos >= 0:
                new_c[item] = free[pos]
                moved_sinkhorn[item] = True

    # Step 4: disambiguation ranks inside every remaining shared leaf; extras are force-moved.
    now_cost = ((res - book[new_c]) ** 2).sum(1)
    d = np.zeros(n, dtype=np.int64)
    overflow: list[int] = []
    for g in find_collision_groups(np.column_stack([codes[:, :2], new_c])):
        ranked = g[np.argsort(now_cost[g], kind="stable")]
        d[ranked] = np.arange(len(ranked))
        overflow.extend(int(i) for i in ranked[num_disambig:])
    for item in sorted(overflow):
        p = int(prefix_id[item])
        free = np.setdiff1d(np.arange(n_codes), new_c[members(p)])
        if not len(free):
            raise RuntimeError(
                f"prefix {tuple(int(v) for v in codes[item, :2])} holds {len(members(p))} items "
                f"and no free level-3 code is left for item {item} "
                f"(leaf exceeds num_disambig={num_disambig})"
            )
        new_c[item] = free[int(np.argmin(((res[item] - book[free]) ** 2).sum(1)))]
        d[item] = 0
        force_moved[item] = True

    sid = np.column_stack([codes[:, :2], new_c, d]).astype(np.int16)
    n_unique = len(np.unique(sid, axis=0))
    if n_unique != n:
        raise RuntimeError(f"conflict handling left {n - n_unique} duplicate SIDs")

    moved = moved_sinkhorn | force_moved
    after_cost = ((res - book[new_c]) ** 2).sum(1)
    sizes = np.asarray([len(g) for g in groups])
    report = {
        "n_items": int(n),
        "n_collision_groups_before": int(len(groups)),
        "n_items_in_collisions_before": int(sizes.sum()),
        "max_group_before": int(sizes.max()) if len(sizes) else 0,
        "n_moved_sinkhorn": int(moved_sinkhorn.sum()),
        "n_force_moved": int(force_moved.sum()),
        "n_disambig_1": int((d > 0).sum()),
        "n_collisions_after": int(n - n_unique),
        "mean_cost_before_moved": float(own_cost[moved].mean()) if moved.any() else 0.0,
        "mean_cost_after_moved": float(after_cost[moved].mean()) if moved.any() else 0.0,
        "mean_cost_increase_moved": (
            float((after_cost[moved] - own_cost[moved]).mean()) if moved.any() else 0.0
        ),
        "prefix_size_max": int(prefix_counts.max()) if n else 0,
    }
    return sid, report
