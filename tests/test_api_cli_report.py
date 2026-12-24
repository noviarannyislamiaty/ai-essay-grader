import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from essay_grader import CRITERIA
from essay_grader.api import create_app
from essay_grader.cli import main
from essay_grader.grader import EssayGrader
from essay_grader.report import class_report_markdown, grade_csv, grade_dataframe


@pytest.fixture
def client(scorer, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return TestClient(create_app(scorer))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_grade_endpoint(client, strong_essay):
    r = client.post("/grade", json={"essay": strong_essay, "prompt_id": "free_transit"})
    assert r.status_code == 200
    body = r.json()
    assert set(body["criteria"]) == set(CRITERIA)
    assert 4 <= body["total"] <= 16 and isinstance(body["needs_human_review"], bool)
    assert body["criteria"]["thesis"]["feedback"]


def test_grade_endpoint_validation(client):
    assert client.post("/grade", json={"essay": "   "}).status_code == 422
    assert client.post("/grade", json={}).status_code == 422
    assert client.post("/grade", json={"essay": "x", "grader": "gpt"}).status_code == 422


def test_grade_endpoint_llm_mode_uses_offline(client, strong_essay):
    r = client.post("/grade", json={"essay": strong_essay, "grader": "llm"})
    assert r.status_code == 200 and r.json()["grader"] == "offline-rules"


def test_batch_endpoint(client, strong_essay, weak_essay):
    r = client.post("/grade/batch", json={"essays": [{"essay": strong_essay}, {"essay": weak_essay}]})
    assert r.status_code == 200 and r.json()["n"] == 2


def test_batch_csv_report(scorer, dataset, tmp_path):
    src = tmp_path / "class.csv"
    dataset.head(12)[["student_id", "prompt_id", "essay"]].to_csv(src, index=False)
    out = grade_csv(src, tmp_path / "out", EssayGrader(scorer), "Test class")
    graded = pd.read_csv(out["paths"]["graded_csv"])
    assert len(graded) == 12 and "thesis_feedback" in graded.columns
    md = (tmp_path / "out" / "class_report.md").read_text()
    assert "# Test class" in md and "Suggested whole-class focus" in md
    assert (tmp_path / "out" / "class_report.png").stat().st_size > 10_000
    assert out["summary"]["n_students"] == 12


def test_grade_dataframe_requires_columns(scorer):
    with pytest.raises(ValueError):
        grade_dataframe(pd.DataFrame({"text": ["x"]}), EssayGrader(scorer))


def test_report_markdown_without_flags(scorer):
    df = pd.DataFrame([{**{c: 3 for c in CRITERIA}, "student_id": "S1", "total": 12,
                        "confidence": 0.9, "needs_human_review": False, "review_reasons": ""}])
    assert "None." in class_report_markdown(df)


def test_cli_generate_and_grade(tmp_path, scorer, strong_essay, capsys):
    out = tmp_path / "d.csv"
    main(["generate-data", "--n", "20", "--seed", "3", "--out", str(out)])
    assert len(pd.read_csv(out)) == 20
    assert "wrote 20 essays" in capsys.readouterr().out
    mpath = tmp_path / "m.pkl"
    scorer.save(mpath)
    main(["grade", "--text", strong_essay, "--model", str(mpath), "--json"])
    res = json.loads(capsys.readouterr().out)
    assert set(res["criteria"]) == set(CRITERIA)
