"""FastAPI service: POST /grade, POST /grade/batch, GET /health."""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import CRITERIA, __version__
from .grader import EssayGrader
from .llm import get_rubric_grader
from .model import RubricScorer
from .service import load_or_train


class GradeRequest(BaseModel):
    essay: str = Field(..., description="Essay text")
    prompt_id: str | None = Field(None, description="Known prompt id, used for the relevance check")
    prompt_text: str | None = Field(None, description="Free-text essay question")
    grader: Literal["model", "llm"] = "model"


class BatchRequest(BaseModel):
    essays: list[GradeRequest] = Field(..., max_length=500)


def create_app(scorer: RubricScorer | None = None) -> FastAPI:
    app = FastAPI(title="Brightleaf Academy (fictional) Essay Grader", version=__version__)
    state: dict = {"grader": EssayGrader(scorer) if scorer else None}

    def grader() -> EssayGrader:
        if state["grader"] is None:
            state["grader"] = EssayGrader(load_or_train())
        return state["grader"]

    def _grade(req: GradeRequest) -> dict:
        if not req.essay.strip():
            raise HTTPException(status_code=422, detail="essay must not be empty")
        if req.grader == "llm":
            res = get_rubric_grader().grade(req.essay, req.prompt_text)
            return {"grader": res.pop("grader"), "criteria": res,
                    "total": sum(res[c]["score"] for c in CRITERIA)}
        return grader().grade(req.essay, req.prompt_id, req.prompt_text).to_dict()

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "criteria": list(CRITERIA)}

    @app.post("/grade")
    def grade(req: GradeRequest):
        return _grade(req)

    @app.post("/grade/batch")
    def grade_batch(req: BatchRequest):
        results = [_grade(r) for r in req.essays]
        return {"n": len(results), "results": results}

    return app


app = create_app()
