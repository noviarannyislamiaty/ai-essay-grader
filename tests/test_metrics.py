import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from essay_grader.metrics import (adjacent_agreement, exact_agreement, mae,
                                  quadratic_weighted_kappa, summarize)


def test_qwk_perfect_agreement():
    assert quadratic_weighted_kappa([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)


def test_qwk_matches_sklearn():
    rng = np.random.default_rng(0)
    a = rng.integers(1, 5, 200)
    b = np.clip(a + rng.integers(-1, 2, 200), 1, 4)
    ours = quadratic_weighted_kappa(a, b, 1, 4)
    assert ours == pytest.approx(cohen_kappa_score(a, b, weights="quadratic"), abs=1e-9)


def test_qwk_reversed_is_negative():
    assert quadratic_weighted_kappa([1, 2, 3, 4], [4, 3, 2, 1]) < 0


def test_qwk_rejects_bad_input():
    with pytest.raises(ValueError):
        quadratic_weighted_kappa([1, 2], [1])


def test_mae_and_agreement():
    t, p = [1, 2, 3, 4], [1, 3, 1, 4]
    assert mae(t, p) == pytest.approx(0.75)
    assert exact_agreement(t, p) == 0.5
    assert adjacent_agreement(t, p) == 0.75
    assert set(summarize(t, p)) == {"qwk", "mae", "exact", "adjacent"}
