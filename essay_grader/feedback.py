"""Rule-based written feedback per rubric criterion (deterministic)."""
from __future__ import annotations

from . import CRITERIA

RUBRIC = {
    "thesis": "States a clear, arguable position with reasons in the introduction.",
    "evidence": "Supports claims with specific facts, data or examples and addresses a counterargument.",
    "organization": "Uses paragraphs, transitions and a conclusion that follow a logical order.",
    "language": "Uses accurate spelling, capitalization and varied, precise sentences.",
}

LEVEL_PRAISE = {
    4: "Excellent", 3: "Good", 2: "Developing", 1: "Beginning",
}


def _thesis_tips(f: dict, score: int) -> list[str]:
    tips = []
    if not f["thesis_in_first_sentence"]:
        tips.append("Open with a sentence that takes a clear side (e.g. 'I argue that ... ').")
    if not f["thesis_has_reason"]:
        tips.append("Add 'because ...' to your thesis so the reader knows your main reasons.")
    if f["n_hedges"] > 0 and score <= 2:
        tips.append("Avoid vague phrases such as 'maybe' or 'everybody knows'; commit to your position.")
    return tips


def _evidence_tips(f: dict, score: int) -> list[str]:
    tips = []
    if f["n_evidence_markers"] < 2:
        tips.append("Support each reason with a specific fact, statistic or example ('According to ...').")
    if f["n_numbers"] == 0:
        tips.append("Include at least one concrete number or data point.")
    if not f["counterargument"]:
        tips.append("Acknowledge an opposing view and explain why your position is still stronger.")
    if f["n_hedges"] and score <= 2:
        tips.append("Personal anecdotes ('my friend told me') are weak evidence; use a reliable source.")
    return tips


def _organization_tips(f: dict, score: int) -> list[str]:
    tips = []
    if f["n_paragraphs"] < 3:
        tips.append("Split the essay into an introduction, body paragraphs and a conclusion.")
    if f["n_transitions"] < 3:
        tips.append("Use transitions (First, Furthermore, However) to connect your ideas.")
    if not f["has_conclusion"]:
        tips.append("End with a conclusion that restates your thesis.")
    return tips


def _language_tips(f: dict, score: int) -> list[str]:
    tips = []
    if f["misspell_rate"] > 0:
        tips.append("Proofread for spelling: several common words are misspelled.")
    if f["lowercase_i"] or f["lower_sentence_starts"]:
        tips.append("Capitalize 'I' and the first word of every sentence.")
    if f["repeated_words"]:
        tips.append("Remove repeated words (e.g. 'very very').")
    if f["avg_sentence_len"] > 30:
        tips.append("Break up very long sentences; end each idea with a full stop.")
    if f["long_word_ratio"] < 0.12 and score <= 3:
        tips.append("Use more precise academic vocabulary (e.g. 'significant' instead of 'big').")
    return tips


_TIPS = {"thesis": _thesis_tips, "evidence": _evidence_tips,
         "organization": _organization_tips, "language": _language_tips}


def criterion_feedback(criterion: str, score: int, features: dict) -> str:
    if criterion not in CRITERIA:
        raise KeyError(criterion)
    head = f"{LEVEL_PRAISE[score]} ({score}/4)."
    tips = _TIPS[criterion](features, score)
    if score == 4:
        return f"{head} Meets the standard: {RUBRIC[criterion].lower()}"
    if not tips:
        return (f"{head} Close to the top level. To reach 4/4, aim for more depth and precision: "
                f"{RUBRIC[criterion].lower()}")
    return f"{head} " + " ".join(tips[:2])


def overall_comment(scores: dict[str, int]) -> str:
    best = max(CRITERIA, key=lambda c: (scores[c], -CRITERIA.index(c)))
    worst = min(CRITERIA, key=lambda c: (scores[c], CRITERIA.index(c)))
    total = sum(scores.values())
    if scores[best] == scores[worst]:
        return f"Total {total}/16. Performance is even across all criteria."
    return (f"Total {total}/16. Strongest area: {best}. "
            f"Focus next on {worst} for the biggest improvement.")
