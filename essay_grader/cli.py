"""Command line interface: python -m essay_grader <command>."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import CRITERIA


def cmd_generate(a):
    from .data import generate_dataset
    df = generate_dataset(n=a.n, seed=a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} essays to {a.out}")


def cmd_train(a):
    from .pipeline import run_training
    s = run_training(a.data, a.model, a.metrics, a.seed)
    m = s["metrics"]
    print(f"train={s['n_train']} test={s['n_test']}")
    print(f"{'model':16s} " + " ".join(f"{c[:5]:>6s}" for c in CRITERIA) + "  meanQWK")
    for k, v in m.items():
        print(f"{k:16s} " + " ".join(f"{v[c]['qwk']:6.3f}" for c in CRITERIA) + f"  {v['mean_qwk']:.3f}")
    print("review flag:", s["review_flag"])
    if a.chart:
        from .charts import evaluation_chart
        test, model = s["_test_df"], s["_model"]
        pred = model.predict(test["essay"], test["prompt_id"])
        p = evaluation_chart(m, test[list(CRITERIA)].sum(axis=1), pred.sum(axis=1), a.chart)
        print(f"chart: {p}")


def cmd_grade(a):
    from .grader import EssayGrader
    from .llm import get_rubric_grader
    from .service import load_or_train
    text = Path(a.file).read_text() if a.file else (a.text or sys.stdin.read())
    if a.llm:
        print(json.dumps(get_rubric_grader().grade(text, a.prompt_text), indent=2))
        return
    res = EssayGrader(load_or_train(a.model)).grade(text, a.prompt_id, a.prompt_text)
    if a.json:
        print(json.dumps(res.to_dict(), indent=2))
        return
    for c in CRITERIA:
        r = res.criteria[c]
        print(f"{c:13s} {r.score}/4  (conf {r.confidence:.2f})  {r.feedback}")
    print(f"TOTAL {res.total}/16  confidence {res.confidence:.2f}")
    print("human review:", "YES - " + "; ".join(res.review_reasons) if res.needs_human_review else "no")
    print(res.overall_feedback)


def cmd_batch(a):
    from .grader import EssayGrader
    from .report import grade_csv
    from .service import load_or_train
    out = grade_csv(a.input, a.out, EssayGrader(load_or_train(a.model)), a.title)
    print(json.dumps(out, indent=2))


def cmd_serve(a):
    import uvicorn
    uvicorn.run("essay_grader.api:app", host=a.host, port=a.port)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="essay-grader", description="Rubric-based essay grader (demo)")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate-data", help="generate the seeded synthetic dataset")
    g.add_argument("--n", type=int, default=600)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--out", default="data/essays.csv")
    g.set_defaults(func=cmd_generate)
    t = sub.add_parser("train", help="train, evaluate on held-out teacher scores, save model")
    t.add_argument("--data", default="data/essays.csv")
    t.add_argument("--model", default="models/rubric_scorer.pkl")
    t.add_argument("--metrics", default="reports/metrics.json")
    t.add_argument("--chart", default="docs/evaluation.png")
    t.add_argument("--seed", type=int, default=42)
    t.set_defaults(func=cmd_train)
    r = sub.add_parser("grade", help="grade one essay")
    r.add_argument("--text")
    r.add_argument("--file")
    r.add_argument("--prompt-id")
    r.add_argument("--prompt-text")
    r.add_argument("--model", default=None)
    r.add_argument("--json", action="store_true")
    r.add_argument("--llm", action="store_true", help="use Claude if ANTHROPIC_API_KEY is set, else offline rules")
    r.set_defaults(func=cmd_grade)
    b = sub.add_parser("batch", help="grade a CSV (student_id, prompt_id, essay) and write a class report")
    b.add_argument("input")
    b.add_argument("--out", default="reports/class_demo")
    b.add_argument("--model", default=None)
    b.add_argument("--title", default="Class report")
    b.set_defaults(func=cmd_batch)
    s = sub.add_parser("serve", help="run the FastAPI server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
