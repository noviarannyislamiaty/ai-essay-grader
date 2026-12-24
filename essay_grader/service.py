"""Shared model loading for CLI and API."""
from __future__ import annotations

import os
from pathlib import Path

from .data import generate_dataset
from .model import RubricScorer

DEFAULT_MODEL_PATH = Path(os.environ.get("ESSAY_GRADER_MODEL", Path(__file__).resolve().parent.parent / "models" / "rubric_scorer.pkl"))


def load_or_train(path: str | Path | None = None, n: int = 600, seed: int = 42) -> RubricScorer:
    """Load a saved scorer; if none exists, train one on the seeded synthetic dataset."""
    path = Path(path or DEFAULT_MODEL_PATH)
    if path.exists():
        return RubricScorer.load(path)
    model = RubricScorer("ridge").fit(generate_dataset(n=n, seed=seed))
    try:
        model.save(path)
    except OSError:
        pass
    return model
