"""Train / evaluate pipeline used by the CLI and the demo."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import CRITERIA
from .grader import EssayGrader
from .llm import OfflineRubricGrader
from .metrics import quadratic_weighted_kappa, summarize
from .model import RubricScorer, train_test_split_df


def evaluate_models(train: pd.DataFrame, test: pd.DataFrame, kinds=("length", "gbr", "ridge")) -> dict:
    results = {}
    fitted = {}
    for kind in kinds:
        m = RubricScorer(kind).fit(train)
        pred = m.predict(test["essay"], test["prompt_id"])
        per = {c: summarize(test[c], pred[c]) for c in CRITERIA}
        total_true, total_pred = test[list(CRITERIA)].sum(axis=1), pred.sum(axis=1)
        per["total"] = {
            "qwk": round(quadratic_weighted_kappa(total_true, total_pred, 4, 16), 4),
            "mae": round(float(np.mean(np.abs(total_true - total_pred))), 4),
        }
        per["mean_qwk"] = round(float(np.mean([per[c]["qwk"] for c in CRITERIA])), 4)
        results[kind] = per
        fitted[kind] = m
    # offline rule grader (the LLM stand-in), no training
    off = OfflineRubricGrader()
    rows = [off.grade(e) for e in test["essay"]]
    per = {c: summarize(test[c], [r[c]["score"] for r in rows]) for c in CRITERIA}
    per["mean_qwk"] = round(float(np.mean([per[c]["qwk"] for c in CRITERIA])), 4)
    results["offline_rules"] = per
    return {"metrics": results, "fitted": fitted}


def review_flag_analysis(model: RubricScorer, test: pd.DataFrame) -> dict:
    """Does the human-review flag catch the essays where the model disagrees with teachers?"""
    g = EssayGrader(model)
    flagged, errs = [], []
    for _, r in test.iterrows():
        res = g.grade(r["essay"], r["prompt_id"])
        flagged.append(res.needs_human_review)
        errs.append(np.mean([abs(res.criteria[c].score - r[c]) for c in CRITERIA]))
    flagged, errs = np.array(flagged), np.array(errs)
    return {
        "flag_rate": round(float(flagged.mean()), 4),
        "mae_flagged": round(float(errs[flagged].mean()), 4) if flagged.any() else None,
        "mae_not_flagged": round(float(errs[~flagged].mean()), 4) if (~flagged).any() else None,
    }


def run_training(data_csv: str | Path, model_path: str | Path, metrics_path: str | Path | None = None,
                 seed: int = 42) -> dict:
    df = pd.read_csv(data_csv)
    train, test = train_test_split_df(df, 0.25, seed)
    ev = evaluate_models(train, test)
    best = ev["fitted"]["ridge"]
    best.save(model_path)
    summary = {"n_train": len(train), "n_test": len(test), "metrics": ev["metrics"],
               "review_flag": review_flag_analysis(best, test), "selected_model": "ridge"}
    if metrics_path:
        Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
        Path(metrics_path).write_text(json.dumps(summary, indent=2))
    summary["_test_df"] = test
    summary["_model"] = best
    return summary
