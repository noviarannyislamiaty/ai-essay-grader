import numpy as np
import pytest

from essay_grader import CRITERIA
from essay_grader.grader import EssayGrader, criterion_confidence
from essay_grader.metrics import quadratic_weighted_kappa
from essay_grader.model import RubricScorer, round_scores
from essay_grader.pipeline import evaluate_models


def test_round_scores_clips_to_scale():
    assert round_scores(np.array([-1.0, 1.4, 2.6, 9.0])).tolist() == [1, 1, 3, 4]


def test_unknown_model_kind_rejected():
    with pytest.raises(ValueError):
        RubricScorer("svm")


def test_unfitted_model_raises():
    with pytest.raises(RuntimeError):
        RubricScorer().predict(["text"])


def test_ridge_reaches_good_qwk_on_holdout(scorer, split):
    test = split[1]
    pred = scorer.predict(test["essay"], test["prompt_id"])
    for c in CRITERIA:
        assert quadratic_weighted_kappa(test[c], pred[c], 1, 4) > 0.70, c


def test_ridge_beats_length_baseline(split):
    ev = evaluate_models(split[0], split[1], kinds=("length", "ridge"))["metrics"]
    assert ev["ridge"]["mean_qwk"] > ev["length"]["mean_qwk"] + 0.1
    assert "offline_rules" in ev


def test_model_save_load_roundtrip(scorer, tmp_path, strong_essay):
    p = tmp_path / "m.pkl"
    scorer.save(p)
    loaded = RubricScorer.load(p)
    assert loaded.predict_one(strong_essay).raw == scorer.predict_one(strong_essay).raw


def test_criterion_confidence():
    assert criterion_confidence(3.0) == 1.0
    assert criterion_confidence(2.5) == 0.5
    assert criterion_confidence(5.0) < criterion_confidence(4.0)


def test_strong_essay_scores_higher_than_weak(scorer, strong_essay, weak_essay):
    g = EssayGrader(scorer)
    s, w = g.grade(strong_essay, "free_transit"), g.grade(weak_essay, "free_transit")
    assert s.total > w.total + 4
    assert all(s.criteria[c].score >= 3 for c in CRITERIA)
    d = s.to_dict()
    assert set(d["criteria"]) == set(CRITERIA) and 0 <= d["confidence"] <= 1


def test_review_flag_for_short_offtopic_and_empty(scorer):
    g = EssayGrader(scorer)
    short = g.grade("Uniforms are good.", "uniforms")
    assert short.needs_human_review and any("short" in r for r in short.review_reasons)
    off = g.grade("I love pizza and football on weekends with my family. " * 4, "uniforms")
    assert off.needs_human_review and any("off-topic" in r for r in off.review_reasons)
    empty = g.grade("   ")
    assert empty.needs_human_review and empty.confidence == 0.0


def test_grading_is_deterministic(scorer, strong_essay):
    g = EssayGrader(scorer)
    assert g.grade(strong_essay).to_dict() == g.grade(strong_essay).to_dict()
