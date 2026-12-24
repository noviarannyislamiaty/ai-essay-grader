"""High-level grading: scores + confidence + human-review flag + feedback."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import CRITERIA
from .features import extract_features
from .feedback import criterion_feedback, overall_comment
from .model import RubricScorer

MIN_WORDS = 15
MAX_WORDS = 1200
REVIEW_CONFIDENCE = 0.60
MIN_RELEVANCE = 0.15


@dataclass
class CriterionResult:
    score: int
    raw: float
    confidence: float
    feedback: str


@dataclass
class GradeResult:
    criteria: dict[str, CriterionResult]
    total: int
    confidence: float
    needs_human_review: bool
    review_reasons: list[str] = field(default_factory=list)
    overall_feedback: str = ""
    grader: str = "feature-model"

    def to_dict(self) -> dict:
        return asdict(self)


def criterion_confidence(raw: float) -> float:
    """1.0 when the raw score sits on an integer, 0.5 when it is halfway between two levels.

    Raw predictions outside the 1-4 scale lose additional confidence.
    """
    dist = abs(raw - round(raw))
    conf = 1.0 - dist
    overshoot = max(0.0, 1.0 - raw, raw - 4.0)
    conf -= min(0.5, overshoot)
    return round(max(0.0, min(1.0, conf)), 3)


class EssayGrader:
    def __init__(self, scorer: RubricScorer, review_confidence: float = REVIEW_CONFIDENCE):
        self.scorer = scorer
        self.review_confidence = review_confidence

    def grade(self, essay: str, prompt_id: str | None = None, prompt_text: str | None = None) -> GradeResult:
        essay = (essay or "").strip()
        feats = extract_features(essay, prompt_id, prompt_text)
        reasons: list[str] = []
        if feats["n_words"] < MIN_WORDS:
            reasons.append(f"essay is very short ({feats['n_words']} words)")
        if feats["n_words"] > MAX_WORDS:
            reasons.append(f"essay is longer than the {MAX_WORDS}-word scope of the model")
        if feats["topic_relevance"] < MIN_RELEVANCE:
            reasons.append("essay may be off-topic for the prompt")

        if feats["n_words"] == 0:
            crit = {c: CriterionResult(1, 1.0, 0.0, "No text submitted.") for c in CRITERIA}
            return GradeResult(crit, 4, 0.0, True, ["empty submission"], "No text submitted.")

        pred = self.scorer.predict_one(essay, prompt_id)
        crit = {}
        for c in CRITERIA:
            s = pred.scores[c]
            crit[c] = CriterionResult(s, round(pred.raw[c], 3), criterion_confidence(pred.raw[c]),
                                      criterion_feedback(c, s, feats))
        conf = sum(r.confidence for r in crit.values()) / len(crit)
        if reasons:
            conf *= 0.6
        conf = round(conf, 3)
        borderline = [c for c in CRITERIA if crit[c].confidence < 0.6]
        if borderline:
            reasons.append("borderline score on: " + ", ".join(borderline))
        scores = {c: crit[c].score for c in CRITERIA}
        if max(scores.values()) - min(scores.values()) >= 3:
            reasons.append("unusually uneven criterion scores")
        if conf < self.review_confidence and "low overall confidence" not in reasons:
            reasons.append("low overall confidence")
        return GradeResult(crit, sum(scores.values()), conf, bool(reasons), reasons,
                           overall_comment(scores))
