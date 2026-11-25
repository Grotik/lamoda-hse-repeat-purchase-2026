# AGENTS.md — Lamoda HSE Repeat Purchase 2026 (Kaggle)

This file defines the engineering rules, domain invariants, validation protocol, and workflow for coding agents (Codex) working in this repository.

## 1. Competition Summary
- **Goal**: Predict the probability (`score`) that each customer makes at least one repeat purchase in `(scoring_date, scoring_date + 3 months]`.
- **Metric**: **AP@20%** (higher is better, ideal = 1.0):
  - `K = ceil(0.20 * N)`, sorted by `score` descending.
  - `AP@20% = (1 / min(K, N_positive)) * sum_{i=1..K} Precision@i * y_i`.
  - Only the top 20% ranked customers affect the score; early false positives near rank 1 heavily penalize every subsequent `Precision@i`.
  - Exact reference implementation lives in `src/metrics.py::ap_at_k`. Never re-implement ad hoc.
- **Temporal contract**:
  - `order_history (<= 2 years) -> 14-day lag -> scoring_date -> 3-month target window`.
  - `cutoff_date = scoring_date - 14 days`.
  - Every order used for features MUST satisfy `order_date <= cutoff_date`.

## 2. Dataset Schema (in project root)
- `train.csv` (75,000 rows, 75,000 unique `customer_id`): `customer_id, scoring_date, target`
  - Cohorts: `2022-01-01` (25k, pos=0.3476), `2022-02-01` (25k, pos=0.3337), `2022-03-01` (25k, pos=0.3392).
- `test.csv` (25,000 rows, 25,000 unique `customer_id`, **0 overlap** with train): `customer_id, scoring_date`
  - Cohort: `2022-04-01` (25k).
- `sample_submission.csv` (25,000 rows): `customer_id, score` (identical order to `test.csv`).
- `orders.parquet`: `customer_id, order_id, order_date, product_id, paid_price, loyalty_percent, discount_percent` (item-level rows; multiple items per `order_id`).
- `products.parquet`: `product_id, brand, category, category2, gender_product`.

## 3. Environment & Hardware
- OS: Windows (PowerShell), Python 3.12.
- Hardware: 12 CPU threads, 16 GB RAM, NVIDIA GTX 1650 (4 GB VRAM).
- Keep memory usage reasonable (prefer `float32`/vectorized pandas or polars over Python loops over orders).
- First-time environment setup:
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```

## 4. Non-Negotiable Anti-Leakage Rules
1. **Strict 14-day cutoff**: Always obtain orders via `src.data.prepare_customer_orders()` or `src.features.registry.build_feature_matrix()`. Never bypass `order_date <= scoring_date - 14d`.
2. **No ID or raw date features**: Never pass `customer_id` or raw `scoring_date` timestamps to models (test is a future cohort `2022-04-01` with disjoint customers).
3. **Cohort-causal global statistics**: Any catalog/brand/category aggregates (brand popularity, category mean price, category repeat cycle, TF-IDF/SVD embeddings) MUST be computed using ONLY orders with `order_date <= cutoff_date` of the cohort being scored (or strictly pre-cutoff), never leaking orders from later cohorts into earlier ones.
4. **In-fold target encoding only**: Any target-dependent encoding (brand/category target rate, stacking meta-features) MUST be fit strictly inside each CV fold on `tr_idx` and applied to `va_idx`/`X_test`.
5. **No test-set leakage**: Do not tune hyperparameters, thresholds, or weights using `test.csv` target guesses or leaderboard probing.

## 5. Validation Protocol & Decision Rules
Every experiment MUST report both validation views via `src/experiment.py`:
1. **Primary CV — `mean_monthly_ap20`**: 5-fold Stratified K-Fold stratified jointly on `(scoring_date, target)`. Compute `AP@20%` separately on each of the 3 monthly cohorts (`2022-01-01`, `2022-02-01`, `2022-03-01`) and average them. This matches the exact test geometry (`N=25,000`, `K=5,000` within a single month).
2. **Temporal Drift Guard — `temporal_mar_ap20`**: Train on `2022-01-01 + 2022-02-01` (50k), validate on `2022-03-01` (25k).

**Acceptance policy**:
- Single-seed `AP@20%` on 25,000 rows has ~`±0.002` top-rank jitter. For reliable feature A/B decisions, prefer `--seeds 42,1024,2026` AND evaluate `mean_monthly_ap20` + `temporal_mar_ap20` **together with smooth ranking metrics (`pr_auc`, `roc_auc`, `logloss`)**.
- Keep a feature/model change if it improves multi-seed `mean_monthly_ap20` (and `pr_auc`/`logloss`) without degrading `temporal_mar_ap20`.
- Also monitor `top20_tie_ratio` (should stay near `0.0`).
- Change one logical hypothesis per run so `experiments/log.csv` remains interpretable.

## 6. Standard Commands
- **Run unit tests** (mandatory after editing `src/`):
  ```powershell
  python -m unittest discover -s tests -v
  ```
- **Run EDA & leakage audit** (run first before feature iteration):
  ```powershell
  python scripts/eda.py
  ```
- **Run an experiment**:
  ```powershell
  python scripts/run_experiment.py --name baseline_lgb --model lightgbm --features rfm,temporal,catalog --use-cache --submit --notes "initial lgb baseline"
  ```
- **Blend saved OOF/test predictions**:
  ```powershell
  python scripts/blend.py --runs exp_lgb,exp_cat,exp_xgb --mode rank --name blend_v1 --submit
  ```

## 7. Repository Architecture & Extension Points
```text
src/
  config.py          # Paths, LAG_DAYS=14, cohorts, seeds
  metrics.py         # Exact AP@20%, P@20%, per-cohort evaluation, tie check
  validation.py      # Stratified (cohort, target) K-Fold + March temporal holdout
  data.py            # Raw loading + prepare_customer_orders() cutoff enforcement
  submission.py      # Strict submission validator & CSV writer
  experiment.py      # CV + temporal runner, OOF/preds saving, experiments/log.csv
  features/
    base.py          # FeatureContext + build_order_baskets()
    rfm.py           # Multi-window RFM, baskets, decay, discount & loyalty
    temporal.py      # Inter-purchase gaps, regularity, same-season-last-year
    catalog.py       # Brand/category/gender diversity, entropy, repeat ratios
    registry.py      # FEATURE_REGISTRY + build_feature_matrix() + caching
  models/
    base.py          # BaseModel interface
    gbdt.py          # HistGBDT, LightGBM, CatBoost, XGBoost wrappers
    registry.py      # MODEL_REGISTRY + create_model()
scripts/
  eda.py             # Data integrity & temporal lag audit -> experiments/eda_summary.json
  run_experiment.py  # Main CLI runner
  blend.py           # Prob / rank / logit blending over oof/ & preds/
tests/
  test_pipeline.py   # Unit tests for AP@20%, lag guardrails, submission & smoke CV
```

### How to Add a New Feature Block
1. Create `src/features/<block_name>.py` implementing a class with `name = "<block_name>"` and `build(self, ctx: FeatureContext) -> pd.DataFrame` indexed by `customer_id`.
2. Register it in `FEATURE_REGISTRY` inside `src/features/registry.py`.
3. Run an A/B experiment comparing previous feature set vs previous + `<block_name>` with `--notes`.
4. Note: Because `--use-cache` hashes only `(tag, block_names, lag)`, omit `--use-cache` or delete stale files in `cache/` whenever you modify an existing block's logic!

### How to Add a New Model / Objective
1. Subclass `BaseModel` in `src/models/` and register it in `src/models/registry.py`.
2. Ensure `predict_proba()` returns finite 1D `float64` scores with minimal ties.
3. For ranking objectives (`lambdarank`, `YetiRank`, `rank:ndcg`), group queries strictly within the same `scoring_date` (never mix customers from different `scoring_date`s in one ranking query, and consider random mini-queries of 500–2000 rows within each cohort).

## 8. Working Protocol for Codex & Multi-Agent Handoff (`TASKS.md`)
This repository uses a two-agent workflow via Git and `TASKS.md`:
- **Architect/Reviewer** analyzes EDA, errors on top-20%, reviews `git diff` for leakage/drift, and queues concrete tasks in `TASKS.md`.
- **Codex (Implementation & Experiment Engineer)** executes tasks from `TASKS.md`.

Follow this loop on every session:
1. Read `TASKS.md`, `experiments/log.csv` (if present), `experiments/eda_summary.json`, and `ROADMAP.md` first.
2. Pick the first `TODO` task in `TASKS.md` (whose dependencies are `DONE` or `READY_FOR_REVIEW`, unless the user names a specific task ID). Mark it `IN_PROGRESS`.
3. Before modifying code, state a brief concrete hypothesis and expected CV impact.
4. Keep raw data files untouched; write generated artifacts only into `cache/`, `experiments/`, `oof/`, `preds/`, `submissions/`.
5. After code edits, run unit tests (`python -m unittest discover -s tests -v`), run the experiment, inspect `experiments/log.csv` delta (both `mean_monthly_ap20` and `temporal_mar_ap20`), and verify `git status` / `git diff` stay clean.
6. Update the task's **Result** block in `TASKS.md` with exact `run_id`, metrics, and observations, then set its Status to `READY_FOR_REVIEW`.
7. Do not commit raw data files or large binaries (`*.parquet`, `*.npy`, `submissions/*.csv` are gitignored). Only commit clean code/config/log updates when a task passes tests, or leave unstaged for review if requested.
8. Never claim a submission is ready unless `src.submission.validate_submission` passed with zero errors.
