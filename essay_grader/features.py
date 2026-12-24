"""Handcrafted linguistic features for rubric scoring."""
from __future__ import annotations

import re

import numpy as np

from .data import MISSPELLINGS
from .prompts import keywords_for

TRANSITION_WORDS = ("first", "second", "furthermore", "moreover", "however", "in addition",
                    "finally", "in conclusion", "therefore", "although", "for instance",
                    "for example", "consequently", "on the other hand")
EVIDENCE_MARKERS = ("according to", "survey", "study", "report", "for example", "for instance",
                    "percent", "found that")
THESIS_MARKERS = ("i argue", "i believe", "this essay", "should", "because")
HEDGES = ("maybe", "i think", "my friend", "everybody knows", "it is what it is")

MISSPELLED = set(MISSPELLINGS.values())

FEATURE_NAMES = [
    "n_words", "log_words", "n_sentences", "avg_sentence_len", "n_paragraphs",
    "type_token_ratio", "long_word_ratio", "n_transitions", "n_evidence_markers",
    "n_numbers", "thesis_in_first_sentence", "thesis_has_reason", "has_conclusion",
    "n_hedges", "misspell_rate", "lowercase_i", "lower_sentence_starts", "repeated_words",
    "counterargument", "topic_relevance",
]


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def topic_relevance(text: str, prompt_id: str | None = None, prompt_text: str | None = None) -> float:
    """Share of the prompt's keywords that appear in the essay (0..1), or 1.0 if unknown."""
    kws = keywords_for(prompt_id, prompt_text)
    if not kws:
        return 1.0
    words = set(re.findall(r"[a-z]+", text.lower()))
    return sum(1 for k in kws if k in words) / len(kws)


def extract_features(text: str, prompt_id: str | None = None, prompt_text: str | None = None) -> dict:
    text = text or ""
    low = text.lower()
    words = re.findall(r"[A-Za-z']+", text)
    lw = [w.lower() for w in words]
    n = len(words)
    sents = _sentences(text)
    first = sents[0].lower() if sents else ""
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    repeated = sum(1 for a, b in zip(lw, lw[1:]) if a == b)
    return {
        "n_words": n,
        "log_words": float(np.log1p(n)),
        "n_sentences": len(sents),
        "avg_sentence_len": n / max(1, len(sents)),
        "n_paragraphs": len(paras),
        "type_token_ratio": len(set(lw)) / max(1, n),
        "long_word_ratio": sum(1 for w in lw if len(w) >= 8) / max(1, n),
        "n_transitions": sum(low.count(t) for t in TRANSITION_WORDS),
        "n_evidence_markers": sum(low.count(t) for t in EVIDENCE_MARKERS),
        "n_numbers": len(re.findall(r"\d+", text)),
        "thesis_in_first_sentence": int(any(m in first for m in ("i argue", "i believe", "should"))),
        "thesis_has_reason": int("because" in first),
        "has_conclusion": int("in conclusion" in low or "to conclude" in low),
        "n_hedges": sum(low.count(h) for h in HEDGES),
        "misspell_rate": sum(1 for w in lw if w in MISSPELLED) / max(1, n),
        "lowercase_i": len(re.findall(r"(?:^|\s)i(?=\s)", text)),
        "lower_sentence_starts": sum(1 for s in sents if s[0].islower()),
        "repeated_words": repeated,
        "counterargument": int(any(k in low for k in ("although", "critics", "opponents", "some people worry", "others believe", "some argue"))),
        "topic_relevance": topic_relevance(text, prompt_id, prompt_text),
    }


def feature_matrix(texts, prompt_ids=None) -> np.ndarray:
    prompt_ids = list(prompt_ids) if prompt_ids is not None else [None] * len(texts)
    return np.array([[extract_features(t, p)[k] for k in FEATURE_NAMES]
                     for t, p in zip(texts, prompt_ids)], dtype=float)
