# TASKS.md — Shared Handoff Board (Architect ↔ Codex)

Shared task queue for coordinating work on **Lamoda HSE Repeat Purchase 2026**.

## Status Legend
- `TODO` — Ready for Codex to pick up (take the first `TODO` task unless user specifies another).
- `IN_PROGRESS` — Currently being implemented/run.
- `READY_FOR_REVIEW` — Implemented, tested, and logged in `experiments/log.csv`; waiting for Architect review (`git diff`, leakage check, error analysis).
- `DONE` — Reviewed and accepted.
- `REVERTED` — Did not pass acceptance policy (`mean_monthly_ap20` + `temporal_mar_ap20`); code reverted, result kept in `experiments/log.csv`.

---

## Active Queue

### [T01] Setup `.venv` & Run Full EDA + Leakage Audit
- **Status**: `TODO`
- **Owner**: Codex
- **Goal**: Prepare Python virtual environment with all ML libraries and inspect real `orders.parquet` + `products.parquet` distributions before building new features.
- **Instructions**:
  1. Create `.venv` in project root (`python -m venv .venv`) and install `requirements.txt` via `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` (always use `.\.venv\Scripts\python.exe` so Windows PowerShell never falls back to global Python).
  2. Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` to confirm green tests.
  3. Run `.\.venv\Scripts\python.exe scripts/eda.py` and verify `experiments/eda_summary.json` is generated.
  4. Check and report in the Result block below:
     - `rows_dropped_future_leak` (is 14-day lag already enforced in `orders.parquet`?)
     - Exact ranges of `discount_percent` and `loyalty_percent` (`0..1` vs `0..100`)
     - Count of `paid_price <= 0` (returns / zero-price items)
     - Missingness in `orders` and `products`
     - Any customers with 0 valid orders in `train` or `test`
- **Acceptance**: `.venv` works, unit tests pass, `experiments/eda_summary.json` exists. Set Status to `READY_FOR_REVIEW`.
- **Result**:
  - _Fill in after running_

---

### [T02] First End-to-End LightGBM Baseline & Validated Submission
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T01`
- **Goal**: Establish baseline `mean_monthly_ap20` and `temporal_mar_ap20` on the starter feature blocks (`rfm,temporal,catalog`) and produce the first validated Kaggle submission.
- **Instructions**:
  1. Run:
     ```powershell
     .\.venv\Scripts\python.exe scripts/run_experiment.py --name baseline_lgb_v1 --model lightgbm --features rfm,temporal,catalog --use-cache --submit --notes "initial lightgbm baseline on rfm+temporal+catalog"
     ```
  2. Verify `submissions/baseline_lgb_v1.csv`, `oof/baseline_lgb_v1.npy`, `preds/baseline_lgb_v1.npy`, `experiments/baseline_lgb_v1_importance.csv`, and `experiments/log.csv`.
  3. Record metrics and top-10 features in the Result block below, and set Status to `READY_FOR_REVIEW`.
- **Acceptance**: Non-trivial `mean_monthly_ap20` (well above ~0.116 random floor), `top20_tie_ratio ~ 0.0`, submission passes `validate_submission`.
- **Result**:
  - `run_id`:
  - `mean_monthly_ap20`:
  - `per_date_ap20` (Jan / Feb / Mar):
  - `temporal_mar_ap20`:
  - `top_features`:
  - `notes`:

---

### [T03] CatBoost & XGBoost Baseline Anchors + Initial Blend Check
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T02`
- **Goal**: Establish 3-family baseline scores on identical `rfm,temporal,catalog` cached features and verify initial ensemble gain.
- **Instructions**:
  1. Run `.\.venv\Scripts\python.exe scripts/run_experiment.py --name baseline_cat_v1 --model catboost --features rfm,temporal,catalog --use-cache --notes "catboost baseline anchor"` and `.\.venv\Scripts\python.exe scripts/run_experiment.py --name baseline_xgb_v1 --model xgboost --features rfm,temporal,catalog --use-cache --notes "xgboost baseline anchor"`.
  2. Run `.\.venv\Scripts\python.exe scripts/blend.py --runs baseline_lgb_v1,baseline_cat_v1,baseline_xgb_v1 --mode prob` (and repeat for `--mode rank` and `--mode logit`).
  3. Record all metrics in the Result block below and set Status to `READY_FOR_REVIEW`.
- **Acceptance**: All 3 runs logged in `experiments/log.csv` with OOF/preds saved; blend OOF reported.
- **Result**:
  - _Fill in after running_

---

## Completed / Reviewed Archive
_(Architect moves reviewed tasks here after checking `git diff` and `experiments/log.csv`.)_
