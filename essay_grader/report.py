"""Batch CSV grading and class report generation."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import CRITERIA
from .grader import EssayGrader

REQUIRED_COLUMNS = ("student_id", "essay")


def grade_dataframe(df: pd.DataFrame, grader: EssayGrader) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"input CSV is missing columns: {missing}")
    rows = []
    for _, r in df.iterrows():
        pid = r.get("prompt_id") if "prompt_id" in df.columns else None
        pid = pid if isinstance(pid, str) else None
        res = grader.grade(str(r["essay"]) if pd.notna(r["essay"]) else "", pid)
        row = {"student_id": r["student_id"], "prompt_id": pid}
        for c in CRITERIA:
            row[c] = res.criteria[c].score
        for c in CRITERIA:
            row[f"{c}_feedback"] = res.criteria[c].feedback
        row.update(total=res.total, confidence=res.confidence,
                   needs_human_review=res.needs_human_review,
                   review_reasons="; ".join(res.review_reasons),
                   overall_feedback=res.overall_feedback)
        rows.append(row)
    return pd.DataFrame(rows)


def class_summary(graded: pd.DataFrame) -> dict:
    return {
        "n_students": int(len(graded)),
        "mean_total": round(float(graded["total"].mean()), 2),
        "criterion_means": {c: round(float(graded[c].mean()), 2) for c in CRITERIA},
        "weakest_criterion": min(CRITERIA, key=lambda c: graded[c].mean()),
        "n_flagged": int(graded["needs_human_review"].sum()),
        "mean_confidence": round(float(graded["confidence"].mean()), 3),
    }


def class_report_markdown(graded: pd.DataFrame, title: str = "Class report") -> str:
    s = class_summary(graded)
    lines = [f"# {title}", "", f"Students graded: **{s['n_students']}**  ",
             f"Mean total score: **{s['mean_total']} / 16**  ",
             f"Flagged for human review: **{s['n_flagged']}**  ",
             f"Mean model confidence: **{s['mean_confidence']}**", "",
             "| Criterion | Class mean (1-4) | % scoring 1-2 |", "|---|---|---|"]
    for c in CRITERIA:
        low = (graded[c] <= 2).mean() * 100
        lines.append(f"| {c} | {s['criterion_means'][c]} | {low:.0f}% |")
    lines += ["", f"**Suggested whole-class focus:** {s['weakest_criterion']}.", "",
              "## Essays for teacher review", ""]
    flagged = graded[graded["needs_human_review"]]
    if flagged.empty:
        lines.append("None.")
    else:
        lines += ["| Student | Total | Confidence | Reason |", "|---|---|---|---|"]
        for _, r in flagged.iterrows():
            lines.append(f"| {r['student_id']} | {r['total']} | {r['confidence']} | {r['review_reasons']} |")
    return "\n".join(lines) + "\n"


def grade_csv(in_csv: str | Path, out_dir: str | Path, grader: EssayGrader,
              title: str = "Class report", chart: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    graded = grade_dataframe(pd.read_csv(in_csv), grader)
    graded.to_csv(out_dir / "graded.csv", index=False)
    (out_dir / "class_report.md").write_text(class_report_markdown(graded, title))
    paths = {"graded_csv": out_dir / "graded.csv", "report_md": out_dir / "class_report.md"}
    if chart:
        from .charts import class_report_chart
        paths["chart_png"] = class_report_chart(graded, out_dir / "class_report.png", title)
    return {"summary": class_summary(graded), "paths": {k: str(v) for k, v in paths.items()}}
