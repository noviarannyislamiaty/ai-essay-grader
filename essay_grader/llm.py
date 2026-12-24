"""Optional LLM rubric grader.

* ``ClaudeRubricGrader`` calls the Anthropic Messages API (model ``claude-sonnet-5-5``).
  It is only constructed when ANTHROPIC_API_KEY is set and is NEVER called in the tests
  (tests use an in-memory fake transport for request/response handling only).
* ``OfflineRubricGrader`` is a deterministic, rule-based stand-in with the same output
  schema. It is what the demo and tests use.
"""
from __future__ import annotations

import json
import os
import re

import httpx

from . import CRITERIA
from .feedback import RUBRIC, criterion_feedback
from .features import extract_features

CLAUDE_MODEL = "claude-sonnet-5-5"
API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"


def build_prompt(essay: str, prompt_text: str | None = None) -> str:
    rubric = "\n".join(f"- {c}: {RUBRIC[c]} (score 1-4)" for c in CRITERIA)
    q = prompt_text or "(not provided)"
    return (
        "You are an experienced English teacher grading a short argumentative essay.\n"
        f"Essay question: {q}\n\nRubric:\n{rubric}\n\n"
        "Return ONLY a JSON object of the form "
        '{"thesis": {"score": int, "feedback": str}, "evidence": {...}, '
        '"organization": {...}, "language": {...}}. Feedback: one or two sentences, '
        "addressed to the student.\n\n<essay>\n" + essay + "\n</essay>"
    )


def parse_llm_json(text: str) -> dict:
    """Extract and validate the rubric JSON from a model reply."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("no JSON object in model reply")
    data = json.loads(m.group(0))
    out = {}
    for c in CRITERIA:
        item = data.get(c)
        if not isinstance(item, dict) or "score" not in item:
            raise ValueError(f"missing criterion {c!r} in model reply")
        score = int(item["score"])
        if not 1 <= score <= 4:
            raise ValueError(f"score for {c} out of range: {score}")
        out[c] = {"score": score, "feedback": str(item.get("feedback", "")).strip()}
    return out


class ClaudeRubricGrader:
    name = "claude"

    def __init__(self, api_key: str | None = None, model: str = CLAUDE_MODEL,
                 transport: httpx.BaseTransport | None = None, timeout: float = 60.0):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set; use OfflineRubricGrader instead")
        self.model = model
        self._client = httpx.Client(transport=transport, timeout=timeout)

    def grade(self, essay: str, prompt_text: str | None = None) -> dict:
        resp = self._client.post(
            API_URL,
            headers={"x-api-key": self.api_key, "anthropic-version": ANTHROPIC_VERSION,
                     "content-type": "application/json"},
            json={"model": self.model, "max_tokens": 1024,
                  "messages": [{"role": "user", "content": build_prompt(essay, prompt_text)}]},
        )
        resp.raise_for_status()
        blocks = resp.json().get("content", [])
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        result = parse_llm_json(text)
        result["grader"] = f"claude:{self.model}"
        return result


class OfflineRubricGrader:
    """Deterministic rule-based rubric grader (no network, no randomness)."""

    name = "offline"

    @staticmethod
    def _scores(f: dict) -> dict[str, int]:
        thesis = 1 + f["thesis_in_first_sentence"] + f["thesis_has_reason"] + int(f["n_hedges"] == 0)
        evidence = 1 + min(2, f["n_evidence_markers"] // 2) + f["counterargument"]
        organization = 1 + int(f["n_paragraphs"] >= 3) + int(f["n_transitions"] >= 3) + f["has_conclusion"]
        errors = f["misspell_rate"] * 100 + f["lowercase_i"] + f["lower_sentence_starts"] + f["repeated_words"]
        language = 4 if errors == 0 else 3 if errors < 2 else 2 if errors < 6 else 1
        clip = lambda v: int(max(1, min(4, v)))  # noqa: E731
        return {"thesis": clip(thesis), "evidence": clip(evidence),
                "organization": clip(organization), "language": clip(language)}

    def grade(self, essay: str, prompt_text: str | None = None) -> dict:
        f = extract_features(essay, prompt_text=prompt_text)
        scores = self._scores(f)
        out = {c: {"score": s, "feedback": criterion_feedback(c, s, f)} for c, s in scores.items()}
        out["grader"] = "offline-rules"
        return out


def get_rubric_grader(prefer_llm: bool = True):
    """Claude adapter when a key is configured, otherwise the offline grader."""
    if prefer_llm and os.environ.get("ANTHROPIC_API_KEY"):
        return ClaudeRubricGrader()
    return OfflineRubricGrader()
