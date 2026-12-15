import numpy as np
import pytest


def assert_same_ranking(items_a, scores_a, items_b, scores_b, tol: float = 1e-3) -> None:
    """Rankings agree up to numerical ties: scores match within `tol`, and an item may differ
    only where it is tied (within `tol`) with the item it swapped with or with the K-th score
    (the cut-off).  Works row by row on [S, K] arrays."""
    items_a, items_b = np.asarray(items_a), np.asarray(items_b)
    scores_a, scores_b = np.asarray(scores_a, np.float64), np.asarray(scores_b, np.float64)
    assert items_a.shape == items_b.shape
    assert np.allclose(scores_a, scores_b, atol=tol), "scores differ"
    for row in range(items_a.shape[0]):
        pos_b = {int(i): j for j, i in enumerate(items_b[row])}
        for j, item in enumerate(items_a[row]):
            if items_b[row, j] == item:
                continue
            if int(item) in pos_b:  # swapped within the list: scores at both ends must tie
                assert abs(scores_b[row, pos_b[int(item)]] - scores_a[row, j]) < tol
            else:  # fell off the cut-off: tied with the last kept score
                assert abs(scores_a[row, j] - scores_a[row, -1]) < tol


@pytest.fixture(scope="session")
def same_ranking():
    return assert_same_ranking
