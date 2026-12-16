"""Precision-recall evaluation with a block bootstrap.

Why PR-AUC (average precision) and not accuracy or ROC AUC: with ~3% positives
a model that says "never fraud" is 97% accurate, and ROC AUC rewards ranking
the huge negative class, which barely matters to an analyst queue. Average
precision summarizes precision over every recall level, so it moves when the
top of the ranking (the cases someone will actually review) gets better.

Why a block bootstrap: fraud comes in bursts, so neighbouring transactions are
not independent. Resampling single rows would understate the variance.
Resampling whole hours keeps a burst together. It is still an approximation:
bursts that cross an hour boundary are split.
"""

from __future__ import annotations

import numpy as np


def average_precision(y: np.ndarray, score: np.ndarray, weight: np.ndarray | None = None) -> float:
    """Average precision (step-wise area under the PR curve), same definition
    as sklearn.metrics.average_precision_score, with optional integer weights."""
    order = np.argsort(-score, kind="mergesort")
    return _ap_sorted(y[order], score[order], None if weight is None else weight[order])


def _ap_sorted(y_s: np.ndarray, s_s: np.ndarray, w_s: np.ndarray | None) -> float:
    w = np.ones_like(y_s, dtype=np.float64) if w_s is None else w_s.astype(np.float64)
    tp = np.cumsum(w * y_s)
    fp = np.cumsum(w * (1 - y_s))
    # last index of each run of tied scores
    last = np.r_[np.nonzero(np.diff(s_s))[0], len(s_s) - 1]
    tp, fp = tp[last], fp[last]
    P = tp[-1]
    if P == 0:
        return float("nan")
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = tp / P
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def block_bootstrap(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    blocks: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Average precision of each score vector on `n_boot` resamples of whole
    blocks (the same resample for every vector, so differences are paired)."""
    rng = np.random.default_rng(seed)
    uniq, block_idx = np.unique(blocks, return_inverse=True)
    sorted_ = {k: (np.argsort(-s, kind="mergesort")) for k, s in scores.items()}
    out = {k: np.empty(n_boot) for k in scores}
    for b in range(n_boot):
        draws = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = draws[block_idx]
        for k, s in scores.items():
            o = sorted_[k]
            out[k][b] = _ap_sorted(y[o], s[o], w[o])
    return out


def ci(samples: np.ndarray, level: float = 0.95) -> list[float]:
    a = (1 - level) / 2
    return [float(np.quantile(samples, a)), float(np.quantile(samples, 1 - a))]
