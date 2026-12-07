# Tata Play Subscriber Retention & Support Copilot

A reproducible, end-to-end capstone repository covering data engineering, churn prediction, customer segmentation, revenue-at-risk prioritisation, and a policy-grounded support copilot. **All data is synthetic and fictional**; the Tata Play name is used only as the scenario framing.

> **Important source-file note:** The supplied reference was a 34-page screenshot PDF. It contains screenshots of the course's `generate_data.py` and `mock_llm.py`, not downloadable source files. The two root-level files in this reconstruction are runnable stand-ins and are explicitly marked as such in their headers. The brief requires the exact original supplied files to be copied unchanged. If Masai provided the original `.py` files separately, replace these two files with those originals before final submission.

## Overview

| Part | Deliverable | What it does |
|---|---|---|
| A | Data Foundation | Audits raw exports, removes duplicate/orphan records, standardises city/status/value fields, writes clean CSVs and SQLite tables, and runs SQL analytics. |
| B | Churn Prediction | Builds leakage-aware recharge aggregates, creates a stratified train/test split, compares baseline and classification models, tunes a Random Forest, saves the model and test probabilities. |
| C | Segments & Revenue at Risk | Creates K-means customer segments, profiles them, models monthly spend, and ranks customers by predicted churn probability × expected next recharge. |
| D | Support Copilot | Classifies tickets, validates structured extraction with Pydantic, retrieves policy chunks, answers grounded policy questions, and writes retention briefs. |

## Reproduce

Use Python 3.11 or 3.12. Run the commands from the repository root, in order:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python generate_data.py
python -m src.part_a
python -m src.part_b
python -m src.part_c
python -m src.part_d
```

Or run the full pipeline:

```bash
python run_all.py
```

`run_all.py` executes Parts A–D in dependency order. Model fitting is deterministic where random seeds are specified. Some results can vary slightly across library versions.

## Part A — Data Foundation: Audit, Clean, Store, Query

- Raw files are written under `data/raw/` by `generate_data.py`.
- `src/part_a.py` creates `outputs/data_audit.csv`, cleans subscribers and recharges without fabricating missing customer values, and writes `data/clean/*.csv`.
- A SQLite database is created at `data/tataplay.db` with `subscribers`, `recharges`, and `plans` tables.
- Four required analytical SQL queries are in `sql/queries.sql`: revenue by plan, subscribers without successful recharges, within-city ranking using `RANK`, `DENSE_RANK`, and `ROW_NUMBER`, and a running recharge total.

## Part B — Churn Prediction You Can Trust

`src/part_b.py` joins subscriber-level features with recharge aggregates and uses the churn label only as the target. It compares a majority-class baseline, logistic regression, a decision tree, and a random forest, then performs a 5-fold grid search on training rows only. The selected pipeline is saved to `outputs/churn_model.joblib`; model metrics and held-out probabilities are saved to `outputs/model_scores.csv` and `outputs/test_scores.csv`.

## Part C — Segments, Spend Model and Revenue at Risk

`src/part_c.py` standardises tenure, weekly viewing hours and monthly recharge amount, evaluates K values from 2 through 8, fits a four-cluster K-means solution, and writes segment assignments and profiles. It compares linear, Ridge and Lasso spend models. The 480 highest-priority records are written to `outputs/retention_priority.csv` using probability-weighted expected next-cycle recharge.

## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

`src/part_d.py` uses the local `mock_llm.py` interface rather than a paid hosted API. It includes bounded retries for rate limits, ticket classification, Pydantic validation for extracted ticket fields, policy chunking and lexical retrieval, a policy evaluation output, and retention brief generation. Policy answers are constrained to retrieved policy text; unsupported questions receive a fallback rather than invented company policy.

Outputs include:

- `outputs/ticket_classification.csv`
- `outputs/ticket_extractions.csv`
- `outputs/rag_eval.csv`
- `outputs/retention_briefs.json`

## Limitations and Next Steps

- This is a synthetic demonstration, not a production retention system or a representation of real Tata Play customer data, policy or pricing.
- The local mock LLM is deterministic and intentionally much simpler than a hosted language model. It does not demonstrate real semantic reasoning.
- Retrieval currently uses lexical overlap. A production version should use the specified local embedding model and a persistent ChromaDB collection, with versioned embeddings and an explicit similarity threshold.
- The reconstruction does not claim exact parity with the course reference metrics. Run the scripts and inspect the generated outputs before submission.
- The original course-provided `generate_data.py` and `mock_llm.py` must replace the reconstructed stand-ins if you have those files separately, because the brief explicitly requires both originals to be committed unchanged.
