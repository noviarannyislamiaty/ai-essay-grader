"""Evaluation metrics for ordinal rubric scores."""
from __future__ import annotations

import numpy as np


def quadratic_weighted_kappa(y_true, y_pred, min_rating: int | None = None, max_rating: int | None = None) -> float:
    """Quadratic weighted kappa (Cohen), implemented from scratch."""
    a = np.asarray(y_true, dtype=int)
    b = np.asarray(y_pred, dtype=int)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    lo = min(a.min(), b.min()) if min_rating is None else min_rating
    hi = max(a.max(), b.max()) if max_rating is None else max_rating
    k = hi - lo + 1
    if k == 1:
        return 1.0
    O = np.zeros((k, k))
    for x, y in zip(a - lo, b - lo):
        O[x, y] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    denom = (W * E).sum()
    return 1.0 if denom == 0 else float(1 - (W * O).sum() / denom)


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def exact_agreement(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def adjacent_agreement(y_true, y_pred, tol: int = 1) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)) <= tol))


def summarize(y_true, y_pred, min_rating=1, max_rating=4) -> dict:
    return {
        "qwk": round(quadratic_weighted_kappa(y_true, y_pred, min_rating, max_rating), 4),
        "mae": round(mae(y_true, y_pred), 4),
        "exact": round(exact_agreement(y_true, y_pred), 4),
        "adjacent": round(adjacent_agreement(y_true, y_pred), 4),
    }
