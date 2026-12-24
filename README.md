# AI Essay Grader with Rubric Feedback

Category: **AI for education / automated essay scoring**
Client: **Brightleaf Academy (fictional)**, an online school. All essays and teacher scores in this repo are **synthetic**, generated locally with a fixed seed.

![Evaluation](docs/evaluation.png)

## Client problem

Brightleaf Academy's English teachers grade hundreds of short argumentative essays every term. Scores drift between teachers and between Monday and Friday, written feedback is often one line, and students wait days for results. The school wanted:

- consistent **rubric scores (1-4)** for four criteria: **thesis, evidence, organization, language**
- **specific written feedback** for each criterion
- a **confidence** value and a **"needs human review"** flag, so teachers check the uncertain essays rather than all of them
- **batch grading** of a class CSV with a **class report**
- an HTTP endpoint the learning platform can call

## Solution

| Component | What it does |
|---|---|
| `essay_grader/data.py` | Seeded synthetic essay generator: 5 prompts, four latent rubric levels per essay, simulated teacher scores with 18% rater disagreement (so QWK = 1.0 is impossible) |
| `essay_grader/features.py` | 20 handcrafted features: length, paragraphs, transitions, evidence markers, numbers, thesis cues, counterargument, misspellings, capitalization, repeated words, prompt relevance |
| `essay_grader/model.py` | One regressor per criterion. Selected model: **Ridge on scaled handcrafted features + word (1-2) and char (3-4) TF-IDF**. Compared against gradient boosting and a length-only baseline |
| `essay_grader/metrics.py` | Quadratic weighted kappa (from scratch, unit-tested against scikit-learn), MAE, exact and adjacent agreement |
| `essay_grader/grader.py` | Rounds and clips scores, computes per-criterion confidence (distance from the nearest score level), flags essays for human review (short, off-topic, borderline score, uneven profile, low confidence) |
| `essay_grader/feedback.py` | Rule-based feedback generator: actionable tips derived from the features, plus an overall comment that names the weakest criterion |
| `essay_grader/llm.py` | Optional **Claude adapter** (`claude-sonnet-5-5`, Anthropic Messages API, used only when `ANTHROPIC_API_KEY` is set) and a deterministic **offline rule grader** with the same output schema |
| `essay_grader/report.py` | Batch CSV grading -> `graded.csv`, `class_report.md`, `class_report.png` |
| `essay_grader/api.py` | FastAPI: `POST /grade`, `POST /grade/batch`, `GET /health` |
| `essay_grader/cli.py` | `python -m essay_grader generate-data / train / grade / batch / serve` |

## Architecture

```
                 essay text (+ prompt id / question)
                               |
          +--------------------+---------------------+
          |                                          |
  features.py                                 llm.py (optional)
  20 handcrafted features                     ClaudeRubricGrader  (needs ANTHROPIC_API_KEY)
  + word/char TF-IDF                          OfflineRubricGrader (deterministic, default)
          |                                          |
  model.py  Ridge x 4 criteria                       |
          |                                          |
  grader.py round/clip -> scores 1-4                 |
            confidence, review flag                  |
          |                                          |
  feedback.py rule-based tips per criterion          |
          |                                          |
          +-------------> GradeResult (JSON) <-------+
                               |
          +--------------------+--------------------+
          |                    |                    |
     cli.py grade        api.py POST /grade    report.py batch CSV
                                               -> graded.csv, class_report.md/.png
```

## How to run

```bash
python3 -m pip install -r requirements.txt

python3 -m essay_grader generate-data              # data/essays.csv (600 essays, seed 42)
python3 -m essay_grader train                      # metrics -> reports/metrics.json, chart -> docs/evaluation.png
python3 -m essay_grader grade --file my_essay.txt --prompt-id homework_ban
python3 -m essay_grader batch data/sample_class.csv --out reports/class_demo --title "Grade 8A"
python3 -m essay_grader serve --port 8000          # FastAPI, docs at http://127.0.0.1:8000/docs

python3 -m pytest -q                               # 39 tests
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/grade -H 'content-type: application/json' \
  -d '{"essay": "School uniforms should be required because ...", "prompt_id": "uniforms"}'
```

The response has `criteria.{thesis,evidence,organization,language}.{score,raw,confidence,feedback}`, `total` (4-16), `confidence`, `needs_human_review`, `review_reasons` and `overall_feedback`. Send `"grader": "llm"` to use the Claude adapter (or the offline rule grader when no key is set).

Prompt ids: `four_day_week`, `homework_ban`, `free_transit`, `learn_to_code`, `uniforms`. Any other question can be passed as `prompt_text`.

## Measured results (from the demo run)

`python3 -m essay_grader train`: 600 synthetic essays, 450 train / 150 held-out test, seed 42.

Quadratic weighted kappa against held-out teacher scores:

| Model | Thesis | Evidence | Organization | Language | Mean QWK |
|---|---|---|---|---|---|
| Length-only baseline | 0.592 | 0.867 | 0.647 | 0.392 | 0.625 |
| Offline rule grader (LLM stand-in) | 0.697 | 0.869 | 0.816 | 0.747 | 0.782 |
| Gradient boosting (handcrafted) | 0.802 | 0.913 | 0.871 | 0.889 | 0.869 |
| **Ridge + TF-IDF (selected)** | **0.903** | **0.926** | **0.908** | **0.860** | **0.899** |

Selected model, per criterion:

| Criterion | QWK | MAE | Exact agreement | Adjacent (within 1) |
|---|---|---|---|---|
| Thesis | 0.903 | 0.207 | 79.3% | 100% |
| Evidence | 0.926 | 0.173 | 82.7% | 100% |
| Organization | 0.908 | 0.200 | 80.7% | 99.3% |
| Language | 0.860 | 0.287 | 72.0% | 99.3% |
| **Total (4-16)** | **0.960** | **0.667** | | |

Human-review flag on the test set: **34.7%** of essays flagged. Mean absolute error per criterion is **0.274** on flagged essays and **0.186** on unflagged ones, so the flag sends teachers the riskier essays, but it is far from perfect. Much of the remaining error is simulated rater noise that no model can predict.

Class report demo (`data/sample_class.csv`: 28 unseen essays from a different seed + 2 edge cases): mean total 9.5/16, weakest criterion *organization*, 13 of 30 flagged. Both edge cases were caught: the off-topic essay ("may be off-topic") and the 4-word essay ("very short").

![Class report](docs/class_report.png)

## What is tested / not tested

**Tested (39 pytest tests, all passing, no network):**
- deterministic data generation, schema and score ranges
- QWK implementation (matches `sklearn.metrics.cohen_kappa_score(weights="quadratic")`), MAE, agreement
- features on strong vs. weak essays, off-topic detection, feedback wording
- model: rounding/clipping, save/load round trip, held-out QWK > 0.70 per criterion, Ridge beats the length baseline
- grader: confidence, review flags for short / off-topic / empty essays, determinism
- offline rule grader; Claude adapter request building and JSON parsing, using an in-memory `httpx.MockTransport` (no real API call)
- FastAPI endpoints (`/health`, `/grade`, `/grade/batch`, validation errors) through `TestClient`
- batch CSV -> graded CSV, markdown report, PNG; CLI `generate-data` and `grade`

**Not tested / limitations:**
- **The real Claude API is never called** in tests or in the demo. Output quality and cost of `ClaudeRubricGrader` are unmeasured.
- **All metrics come from synthetic data.** The generator and the features were designed together, so the numbers are optimistic. Real essays need real teacher scores, a calibration study, and a fairness check across student groups (for example English-language learners) before any use.
- The spelling check is a small list of common misspellings, not a full spell checker.
- English only, short argumentative essays (roughly 20-1,200 words).
- `serve` was smoke-tested by hand with one request; there are no load or security tests.
- Scores are meant to support teachers, not replace them: flagged essays should always be read by a person.

## Project layout

```
essay_grader/   package (data, features, model, metrics, grader, feedback, llm, report, charts, api, cli)
tests/          pytest suite
data/           essays.csv (synthetic, seed 42), sample_class.csv
models/         rubric_scorer.pkl (created by `train`; retrained automatically if missing)
reports/        metrics.json, class_demo/
docs/           evaluation.png, class_report.png
```
