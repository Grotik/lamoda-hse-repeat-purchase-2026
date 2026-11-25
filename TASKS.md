# TASKS.md — Shared Handoff Board (Architect ↔ Codex)

Shared task queue for coordinating work on **Lamoda HSE Repeat Purchase 2026**.

## Status Legend
- `TODO` — Ready for Codex to pick up (take the first `TODO` task unless user specifies another).
- `IN_PROGRESS` — Currently being implemented/run.
- `READY_FOR_REVIEW` — Implemented, tested, and logged in `experiments/log.csv`; waiting for Architect review (`git diff`, leakage check, error analysis).
- `DONE` — Reviewed and accepted.
- `REVERTED` — Did not pass acceptance policy (`mean_monthly_ap20` + `temporal_mar_ap20`); code reverted, result kept in `experiments/log.csv`.

---

## Architect Insights & Current Best Benchmarks
- **HUGE FINDING from T05 (`pricing_category`)**:
  - `fe_lgb_pricing_cat_v1` **strictly improved `ROC-AUC` and `logloss` on ALL THREE MONTHS (Jan, Feb, AND Mar!)**:
    - Overall `PR-AUC`: `0.756679 -> 0.757120` (**`+0.000441`**)
    - Overall `ROC-AUC`: `0.846601 -> 0.847012` (**`+0.000411`**)
    - Overall `logloss`: `0.450985 -> 0.450509` (**`-0.000476`**)
  - Single-seed `AP@20%` on 25,000 rows has ~`±0.002` top-rank jitter (which masked `pricing_category`'s true gain on March).
  - **Action taken**: Added `--seeds 42,1024,2026` multi-seed bagging to `src/experiment.py` and `scripts/run_experiment.py`! All feature A/B tests from `T06` onward MUST use `--seeds 42,1024,2026` and track `mean_monthly_ap20` + `temporal_mar_ap20` + `pr_auc` + `logloss` together.
  - **`pricing_category` is ACCEPTED** into our core feature stack (`rfm,temporal,catalog,pricing_category`).
- **Current Best OOF Ensemble** (5 saved single-seed runs: `lgb_v2 + pricing_cat + sessions + cat + xgb` logit blend):
  - **`mean_monthly_ap20 = 0.722446`** (`PR-AUC = 0.758154`, `logloss = 0.450087`).

---

## Active Queue

### [T06] Multi-Seed Anchor + Feature Block `cohort_norm` (Anti-March-Shock Stabilization)
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T05` (`DONE`)
- **Hypothesis**:
  1. Multi-seed LightGBM (`--seeds 42,1024,2026`) on `rfm,temporal,catalog,pricing_category` will convert `pricing_category`'s huge `PR-AUC`/`logloss` gain into a clean, stable `mean_monthly_ap20` & `temporal_mar_ap20` jump.
  2. Adding `cohort_norm` (12 strictly within-`scoring_date` rank-percentiles) will protect against the March 2022 panic-buying/price/discount shock on `2022-04-01` and improve `temporal_mar_ap20`.
- **Instructions**:
  1. First run the 3-seed anchor on our accepted feature stack (also `--submit` to save a strong updated candidate submission):
     ```powershell
     .\.venv\Scripts\python.exe scripts/run_experiment.py --name lgb_ms3_pricing_v1 --model lightgbm --features rfm,temporal,catalog,pricing_category --seeds 42,1024,2026 --use-cache --submit --notes "3-seed lgb anchor on rfm+temporal+catalog+pricing_category"
     ```
  2. Create `src/features/cohort_norm.py` implementing `CohortNormFeatureBlock` (`name = "cohort_norm"`) and register it in `src/features/registry.py`.
  3. Keep it **lean (12 rank-percentile columns only)**: compute directly from `ctx.baskets`/`ctx.orders` and apply `.groupby(DATE_COL)[col].rank(pct=True)` strictly within each `scoring_date` (zero cross-cohort leakage!) for:
     - `recency_days`, `orders_30d`, `orders_90d`, `orders_365d`, `spend_30d`, `spend_365d`, `decay_orders_hl30`, `decay_orders_hl90`, `decay_orders_hl180`, `mean_item_price`, `mean_discount`, `mean_loyalty`.
  4. Add unit test in `tests/test_pipeline.py` verifying cohort isolation (perturbing values in cohort B leaves cohort A rank-percentiles bit-for-bit identical!).
  5. Run unit tests (`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`), then run 3-seed A/B experiment:
     ```powershell
     .\.venv\Scripts\python.exe scripts/run_experiment.py --name fe_lgb_ms3_cohort_norm_v1 --model lightgbm --features rfm,temporal,catalog,pricing_category,cohort_norm --seeds 42,1024,2026 --use-cache --notes "add 12-col within-cohort rank-percentile block"
     ```
  6. Also report OOF vs TEST prediction mean/std/q80 for both runs in Result below, and set Status to `READY_FOR_REVIEW`.
- **Acceptance**: Zero cross-cohort leakage, tests pass, clear 3-seed A/B comparison across `mean_monthly_ap20`, `temporal_mar_ap20`, `pr_auc`, and `logloss`.
- **Result**:
  - _Fill in after running_

---

### [T07] Feature Block `catalog_deep` — Historical Pre-Cutoff Brand/Category2 Repeat Propensity + Native Categoricals
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T06`
- **Hypothesis**: Right now the model has ZERO knowledge of *which* `brand` (4,505 values) or *which* `category2` (103 values) each customer buys. Computing **strictly pre-cutoff** historical 90-day repeat propensity and median next-order gap per `(scoring_date, category2)` and `(scoring_date, brand)`, plus cohort-local popularity/momentum and native categorical columns (`top1`/`last` brand & category2), unlocks the single biggest unused table signal — especially for both LightGBM and CatBoost!
- **Instructions**:
  1. Create `src/features/catalog_deep.py` implementing `CatalogDeepFeatureBlock` (`name = "catalog_deep"`) and register it in `src/features/registry.py`.
  2. **CRITICAL ANTI-LEAKAGE DESIGN** (every statistic computed strictly per `scoring_date` using ONLY `ctx.orders` / `ctx.baskets` of that `scoring_date`, which are already `<= cutoff_date`):
     - **A. Historical 90-day repeat propensity & next-order gap (100% target-free & future-free)**:
       - On `ctx.baskets` (sorted by `[customer_id, order_date, order_id]`), compute `next_order_date = groupby(customer_id)["order_date"].shift(-1)` and `next_gap_days = (next_order_date - order_date).dt.days`.
       - Select ONLY historical baskets with `days_before_cutoff >= 90` (so `(order_date, order_date + 90d]` is 100% strictly `<= cutoff_date` — NEVER crosses into the lag or target window!).
       - Define `hist_rep90 = next_gap_days.le(90).fillna(False).astype(np.float64)` (1 if customer ordered again within 90 days before cutoff, else 0).
       - Map `(customer_id, order_id) -> (hist_rep90, next_gap_days)` onto `ctx.orders` rows belonging to those eligible historical baskets (`days_before_cutoff >= 90`).
       - Within each `scoring_date`, compute global cohort prior `p0 = hist_rep90.mean()` and `g0 = next_gap_days.median()`.
       - Compute Empirical Bayes smoothed repeat rate per `(scoring_date, category2)` with smoothing `m = 30.0`: `(sum + m * p0) / (count + m)` and smoothed median/mean next gap; similarly per `(scoring_date, brand)` with smoothing `m = 50.0`.
       - Map these lookup tables back to ALL of each customer's pre-cutoff items (`ctx.orders`) — unseen brands/cat2 get cohort prior `(p0, g0)` — and aggregate per customer:
         - `cat2_hist_rep90_mean`, `cat2_hist_rep90_max`, `cat2_hist_rep90_last_order`
         - `brand_hist_rep90_mean`, `brand_hist_rep90_max`, `brand_hist_rep90_last_order`
         - `cat2_hist_next_gap_mean`, `brand_hist_next_gap_mean`
     - **B. Cohort-local brand/category2 popularity & recency momentum**:
       - Per `(scoring_date, brand)`: `log1p(n_unique_customers)` (`brand_pop_log`) and `share_of_brand_items_in_last_60d` (`brand_momentum_60d`, catches rising/exiting brands in Feb–Mar 2022!).
       - Per `(scoring_date, category2)`: `log1p(n_unique_customers)` (`cat2_pop_log`).
       - Aggregate per customer: `brand_pop_log_mean`, `brand_pop_log_last_order`, `brand_momentum_60d_mean`, `brand_momentum_60d_last_order`, `cat2_pop_log_mean`.
     - **C. Native categorical features (6 columns, `category` dtype)**:
       - `top1_brand`, `last_brand`, `top1_category2`, `last_category2`, `last_category`, `last_gender_product` (use most frequent value per customer with deterministic tie-breaking, and value from customer's last basket; keep as `category` dtype — `LightGBMModel`, `CatBoostModel`, and `XGBoostModel` all support categoricals natively via `_detect_cat_cols`!).
  3. Add unit tests in `tests/test_pipeline.py` verifying:
     - Cohort isolation (perturbing orders in cohort B does NOT change `cat2_hist_rep90_*` or `brand_pop_*` in cohort A!).
     - Cutoff safety (baskets with `days_before_cutoff < 90` are NEVER used as labeled rows when computing `hist_rep90`, and post-cutoff orders are dropped).
  4. Run unit tests + 3-seed A/B experiments on **both LightGBM AND CatBoost** (since CatBoost shines on native high-cardinality `brand`/`category2`!):
     - `fe_lgb_ms3_catalog_deep_v1` (on best feature stack from `T06` + `catalog_deep`, `--seeds 42,1024,2026 --use-cache`)
     - `fe_cat_ms3_catalog_deep_v1` (CatBoost on same stack, `--seeds 42,1024,2026 --use-cache` — or 1 seed if CatBoost 3-seed takes >5 min; note runtime!)
  5. Record exact metrics, deltas, and top new features in Result below; set Status to `READY_FOR_REVIEW`.
- **Acceptance**: Zero leakage across cohorts or past `cutoff_date`, unit tests pass, strong CV/PR-AUC/logloss gain on LightGBM and/or CatBoost.
- **Result**:
  - _Fill in after running_

---

## Completed / Reviewed Archive

### [T01] Setup `.venv` & Run Full EDA + Leakage Audit — `DONE`
- `.venv` (Python 3.12.6), `1,213,206` order rows, `564,710` products, `0` nulls, `0` future leaks (`min_days=14`, `max_days=745`), `discount_percent` in `[0, 81]`, `loyalty_percent` in `[0, 56]`, `paid_price` in `[0.0, 1866.402]`.

### [T02] First End-to-End LightGBM Baseline & Validated Submission — `DONE`
- `baseline_lgb_v1` (`111` cols): `mean_monthly_ap20 = 0.720702`, `temporal_mar_ap20 = 0.711895`, `roc_auc = 0.846484`, `logloss = 0.451246`.

### [T03] CatBoost & XGBoost Baseline Anchors + Initial Blend Check — `DONE`
- `baseline_cat_v1`: `0.718407` / `0.704723`; `baseline_xgb_v1`: `0.720215` / `0.710968`. Equal `logit` blend: `0.721653` (`+0.000951`).

### [T04] & [T04b] `sessions_rhythm` & `sessions_core` — `DONE` (Retained for Ensemble Diversity)
- `baseline_lgb_v2` (smooth logloss ES): `mean_monthly_ap20 = 0.720813`, `temporal_mar_ap20 = 0.711895`, `pr_auc = 0.756679`, `logloss = 0.450985`.
- `fe_lgb_sessions_v1` (`167` cols): `0.719820` CV, **`0.713546` temporal_mar (+0.00165)**; `fe_lgb_sessions_core_v1` (`125` cols): `0.720317` CV, `0.712056` temporal_mar. Kept as feature-diverse ensemble member.

### [T05] Feature Block `pricing_category` — `DONE` (ACCEPTED into Core Stack)
- Clean, strictly cohort-causal implementation (`28` cols, 7/7 tests pass including cohort isolation test).
- `fe_lgb_pricing_cat_v1` (`139` cols): **`pr_auc = 0.757120 (+0.000441)`**, **`roc_auc = 0.847012 (+0.000411)`**, **`logloss = 0.450509 (-0.000476)`** — strictly improved `ROC-AUC` and `logloss` on ALL 3 months (Jan, Feb, Mar)! Top features: `days_since_last_loyalty_order` (#11), `cat_recency_clothes` (#14), `cat_recency_footwear` (#19), `cat_recency_accessories` (#20). Single-seed Mar `AP@20%` jitter motivated adding `--seeds` multi-seed bagging.
