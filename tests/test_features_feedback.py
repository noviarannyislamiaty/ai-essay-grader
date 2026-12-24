from essay_grader import CRITERIA
from essay_grader.features import FEATURE_NAMES, extract_features, feature_matrix, topic_relevance
from essay_grader.feedback import criterion_feedback, overall_comment


def test_features_capture_quality_differences(strong_essay, weak_essay):
    s, w = extract_features(strong_essay, "free_transit"), extract_features(weak_essay, "free_transit")
    assert set(s) == set(FEATURE_NAMES)
    assert s["thesis_in_first_sentence"] == 1 and s["thesis_has_reason"] == 1
    assert s["n_paragraphs"] == 5 and w["n_paragraphs"] == 1
    assert s["misspell_rate"] == 0 and w["misspell_rate"] > 0
    assert w["repeated_words"] >= 2 and w["lowercase_i"] >= 1
    assert s["counterargument"] == 1 and s["has_conclusion"] == 1


def test_feature_matrix_shape():
    X = feature_matrix(["One sentence.", "Two. Sentences here."])
    assert X.shape == (2, len(FEATURE_NAMES))


def test_topic_relevance_detects_off_topic():
    assert topic_relevance("I love pizza and football.", "uniforms") == 0
    assert topic_relevance("School uniforms help students feel equal.", "uniforms") > 0.5
    assert topic_relevance("anything", None) == 1.0


def test_feedback_gives_actionable_tips_for_weak_essay(weak_essay):
    f = extract_features(weak_essay)
    fb = criterion_feedback("language", 1, f)
    assert fb.startswith("Beginning (1/4)")
    assert "spelling" in fb.lower() or "capitalize" in fb.lower()
    assert "conclusion" in criterion_feedback("organization", 1, f).lower() or \
           "paragraph" in criterion_feedback("organization", 1, f).lower()


def test_feedback_for_top_score_is_positive(strong_essay):
    f = extract_features(strong_essay)
    for c in CRITERIA:
        assert "Meets the standard" in criterion_feedback(c, 4, f)


def test_overall_comment_names_weakest_area():
    msg = overall_comment({"thesis": 4, "evidence": 3, "organization": 2, "language": 3})
    assert "12/16" in msg and "organization" in msg and "thesis" in msg
    assert "even" in overall_comment({c: 2 for c in CRITERIA})
