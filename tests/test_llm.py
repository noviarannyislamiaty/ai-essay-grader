import json

import httpx
import pytest

from essay_grader import CRITERIA
from essay_grader.llm import (CLAUDE_MODEL, ClaudeRubricGrader, OfflineRubricGrader, build_prompt,
                              get_rubric_grader, parse_llm_json)

REPLY = {c: {"score": 3, "feedback": f"ok {c}"} for c in CRITERIA}


def test_offline_grader_is_deterministic_and_ordered(strong_essay, weak_essay):
    g = OfflineRubricGrader()
    a, b = g.grade(strong_essay), g.grade(strong_essay)
    assert a == b and a["grader"] == "offline-rules"
    w = g.grade(weak_essay)
    assert sum(a[c]["score"] for c in CRITERIA) > sum(w[c]["score"] for c in CRITERIA)


def test_factory_uses_offline_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert isinstance(get_rubric_grader(), OfflineRubricGrader)
    with pytest.raises(RuntimeError):
        ClaudeRubricGrader()


def test_prompt_contains_rubric_and_essay():
    p = build_prompt("My essay text.", "Should homework be banned?")
    assert "My essay text." in p and "homework" in p
    for c in CRITERIA:
        assert c in p


def test_parse_llm_json_valid_and_invalid():
    out = parse_llm_json("Here you go:\n" + json.dumps(REPLY))
    assert out["thesis"]["score"] == 3
    with pytest.raises(ValueError):
        parse_llm_json("no json here")
    bad = dict(REPLY, language={"score": 7})
    with pytest.raises(ValueError):
        parse_llm_json(json.dumps(bad))


def test_claude_adapter_with_fake_transport_makes_no_network_call():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["headers"] = request.headers
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"content": [{"type": "text", "text": json.dumps(REPLY)}]})

    g = ClaudeRubricGrader(api_key="test-key", transport=httpx.MockTransport(handler))
    res = g.grade("An essay.", "A question?")
    assert seen["body"]["model"] == CLAUDE_MODEL == "claude-sonnet-5-5"
    assert seen["headers"]["x-api-key"] == "test-key"
    assert res["grader"] == "claude:claude-sonnet-5-5" and res["evidence"]["score"] == 3
