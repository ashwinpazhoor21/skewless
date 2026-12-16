import numpy as np
from sklearn.metrics import average_precision_score

from skewless import metrics


def test_average_precision_matches_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = 2000
        y = (rng.random(n) < 0.05).astype(int)
        s = np.round(rng.random(n) + y * 0.3, 2)  # rounding creates ties
        w = rng.integers(0, 3, n)
        assert np.isclose(metrics.average_precision(y, s), average_precision_score(y, s))
        assert np.isclose(metrics.average_precision(y, s, w), average_precision_score(y, s, sample_weight=w))


def test_block_bootstrap_is_paired_and_seeded():
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.05).astype(int)
    a = rng.random(5000) + y
    blocks = np.arange(5000) // 50
    b1 = metrics.block_bootstrap(y, {"a": a, "a2": a.copy()}, blocks, n_boot=50, seed=3)
    b2 = metrics.block_bootstrap(y, {"a": a}, blocks, n_boot=50, seed=3)
    assert np.array_equal(b1["a"], b1["a2"])  # same resample for every score vector
    assert np.array_equal(b1["a"], b2["a"])
    lo, hi = metrics.ci(b1["a"])
    assert lo <= metrics.average_precision(y, a) <= hi
