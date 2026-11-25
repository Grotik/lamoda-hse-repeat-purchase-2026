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
- **Current Best Single Model**: `baseline_lgb_v1` — `mean_monthly_ap20 = 0.720702` (`0.720813` after fixing LightGBM early stopping to smooth `binary_logloss`), `temporal_mar_ap20 = 0.711895`.
- **Current Best Temporal Holdout**: `fe_lgb_sessions_v1` — `temporal_mar_ap20 = 0.713546` (`+0.001651` over baseline!).
- **Current Best Blends**:
  - 3-family equal logit blend (`baseline_lgb_v1 + cat_v1 + xgb_v1`): **`0.721653`** (`+0.000951`).
  - 2-model feature-diverse blend (`0.7 * baseline_lgb_v1 + 0.3 * fe_lgb_sessions_v1`): **`0.722442`** (`+0.001740`, `logloss 0.450935`!).
- **Key Diagnosis from T04**: Adding all `56` `sessions_rhythm` columns at once introduced collinearity/overfitting (trees stopped ~60 iters earlier, `logloss` rose `0.45098 -> 0.45131`), even though the top session features (`decay_sessions7_hl180`, `decay_days_hl180`, `p_alive_empirical`, `orders_per_session_14d`, `recency_minus_s7_gap_mean`) drove #1/#2/#4 gain and `+0.00165` on March temporal holdout!
- **Engineering Fixes Applied by Architect**:
  - `src/models/gbdt.py`: LightGBM now stops early on smooth `binary_logloss` (`first_metric_only=True`) and uses LightGBM 4.7 `eval_X`/`eval_y` (eliminating warning + noisy AP@20% early stopping).
  - `src/features/temporal.py`: switched deprecated `dt.dayofweek` to `dt.day_of_week`.
- **Feature Discipline Rule Going Forward**: Keep new feature blocks **lean and non-redundant** (~12–25 orthogonal features per block, avoid duplicating existing windows/decays!).

---

## Active Queue

### [T04b] Lean `sessions_core` Ablation (Prune Redundant Columns from `sessions_rhythm`)
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T04` (`DONE`)
- **Hypothesis**: Keeping only the ~14 highest-signal, non-redundant session/burst/survival features from `sessions_rhythm` (instead of all 56) will preserve the `+0.00165` March temporal gain while removing overfitting on Jan/Feb and beating `0.720813` single-model CV!
- **Instructions**:
  1. Register a lightweight block `sessions_core` in `src/features/sessions_rhythm.py` (reusing `SessionsRhythmFeatureBlock` and selecting ONLY these 14 orthogonal columns):
     - `decay_sessions7_hl180`, `decay_sessions7_hl90`, `decay_sessions7_hl365`, `decay_days_hl180`
     - `p_alive_empirical`, `expected_90d_poisson`
     - `orders_per_session_7d`, `orders_per_session_14d`, `same_day_order_share`, `burst_order_share_7d`
     - `recency_minus_s7_gap_mean`, `recency_over_s7_gap_median`, `s7_gap_cv`, `active_month_density`
  2. Register `"sessions_core"` in `FEATURE_REGISTRY` inside `src/features/registry.py`.
  3. First re-run the clean LightGBM anchor with the updated `logloss` early stopping on baseline features (`baseline_lgb_v2`):
     ```powershell
     .\.venv\Scripts\python.exe scripts/run_experiment.py --name baseline_lgb_v2 --model lightgbm --features rfm,temporal,catalog --use-cache --notes "lgb anchor with smooth logloss early stopping"
     ```
  4. Then run A/B test with `sessions_core`:
     ```powershell
     .\.venv\Scripts\python.exe scripts/run_experiment.py --name fe_lgb_sessions_core_v1 --model lightgbm --features rfm,temporal,catalog,sessions_core --use-cache --notes "lean 14-feature sessions_core ablation"
     ```
  5. Run unit tests (`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`), record exact deltas vs `baseline_lgb_v2` in Result below, and set Status to `READY_FOR_REVIEW`.
- **Acceptance**: Clean A/B comparison against `baseline_lgb_v2`; keep `sessions_core` for `T05` if both `mean_monthly_ap20` and `temporal_mar_ap20` improve (or log exact decision).
- **Result**:
  - _Fill in after running_

---

### [T05] Feature Block `pricing_category` — 7-Category Mix, Reconstructed Full Price & Loyalty Dynamics
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T04b`
- **Hypothesis**: Explicit per-category (`CLOTHES`, `FOOTWEAR`, `PERFUME & BEAUTY`, `HOME`, `ACCESSORIES`, etc.) shares/recencies, true pre-discount prices (`0..100` scale verified in EDA), cohort-causal relative price vs `category2` median, and loyalty-tier trajectory add orthogonal assortment and VIP-status signal to pure RFM/rhythm.
- **Instructions**:
  1. Create `src/features/pricing_category.py` implementing `PricingCategoryFeatureBlock` (`name = "pricing_category"`) and register it in `src/features/registry.py`.
  2. Keep the block **lean (~25–30 orthogonal features)**, strictly from `ctx.orders` / `ctx.baskets`, zero future leakage:
     - **All 7 `category` shares & recencies**: item share (`cat_item_share_<cat>`) and recency (`cat_recency_<cat>`, NaN if never bought) for each of the 7 `category` values (14 cols total). Normalize names with `re.sub(r"[^a-z0-9]+", "_", val.lower()).strip("_")`.
     - **Reconstructed full price** (`discount_percent` is `0..100`):
       - `full_price = paid_price / np.clip(1.0 - discount_percent / 100.0, 0.05, 1.0)`
       - `mean_full_price`, `effective_discount_rate = 1 - sum(paid_price) / (sum(full_price) + 1e-5)`.
     - **Cohort-causal relative price vs `category2`**:
       - Compute median `paid_price` per `(scoring_date, category2)` using ONLY `ctx.orders` of that exact `scoring_date` (strictly `<= cutoff_date`, NEVER pooled across cohorts!).
       - `rel_price_cat2_mean`, `rel_price_cat2_std`, `rel_price_cat2_last_order` (`paid_price / (cat2_median + 1e-3)`).
     - **Loyalty & discount dynamics** (`loyalty_percent` is `0..100`):
       - `loyalty_mean_90d`, `loyalty_trend_90_365` (`loyalty_mean_90d - loyalty_mean_365d`), `loyalty_ge15_order_share`, `days_since_last_loyalty_order`.
       - `heavy_discount_share_30`, `discount_mean_90d`, `discount_trend_90_365`.
     - **Basket recent trend**: `aov_last3_over_all`, `items_last3_over_all`.
  3. Add unit test in `tests/test_pipeline.py` (including cohort-causal check verifying `rel_price_cat2` for cohort A does NOT change when cohort B prices change!).
  4. Run unit tests + A/B experiment on LightGBM using the best winning feature set from `T04b` + `pricing_category`:
     - Name: `fe_lgb_pricing_cat_v1`
  5. Log delta vs previous best in Result block and set Status to `READY_FOR_REVIEW`.
- **Acceptance**: Improves `mean_monthly_ap20` without degrading `temporal_mar_ap20`; strictly cohort-causal stats; unit tests pass.
- **Result**:
  - _Fill in after running_

---

### [T06] Feature Block `cohort_norm` — Within-Cohort Rank-Percentile Stabilization (Anti-March-Shock)
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T05`
- **Hypothesis**: Because `2022-04-01` experienced a strong March 2022 panic-buying & price/discount shock (`orders_30d +45%`, `mean_price +20%`, `mean_disc -10pp`), adding strictly within-`scoring_date` rank-percentiles (`pct=True`) for the ~12 most drifting/high-gain features will stabilize rankings across cohorts and improve `temporal_mar_ap20` and leaderboard transfer.
- **Instructions**:
  1. Create `src/features/cohort_norm.py` implementing `CohortNormFeatureBlock` (`name = "cohort_norm"`) and register in `src/features/registry.py`.
  2. Keep it **lean (12 rank-percentile columns only — no duplicate z-scores!)**: compute directly from `ctx.baskets`/`ctx.orders` and apply `.groupby(DATE_COL)[col].rank(pct=True)` strictly within each `scoring_date` for:
     - `recency_days`, `orders_30d`, `orders_90d`, `orders_365d`, `spend_30d`, `spend_365d`, `decay_orders_hl30`, `decay_orders_hl90`, `decay_orders_hl180`, `mean_item_price`, `mean_discount`, `mean_loyalty`.
  3. Add unit test confirming cohort isolation (changing customer values in cohort B leaves cohort A rank-percentiles bit-for-bit identical!).
  4. Run tests + A/B experiment (`fe_lgb_cohort_norm_v1`) on top of the best feature set from `T05`.
  5. Also inspect OOF vs TEST prediction mean/quantiles (does `TEST` mean move closer to `OOF` mean `0.340` from `0.3461`?) and record in Result; set Status to `READY_FOR_REVIEW`.
- **Acceptance**: Improves or preserves `mean_monthly_ap20` AND improves `temporal_mar_ap20`; zero cross-cohort leakage.
- **Result**:
  - _Fill in after running_

---

## Completed / Reviewed Archive

### [T01] Setup `.venv` & Run Full EDA + Leakage Audit — `DONE`
- `.venv` (Python 3.12.6) created, `requirements.txt` installed, 5/5 tests pass.
- `experiments/eda_summary.json`: `1,213,206` order rows, `564,710` products, `0` nulls, `0` future leaks (`min_days=14`, `max_days=745`), `discount_percent` in `[0, 81]`, `loyalty_percent` in `[0, 56]`, `paid_price` in `[0.0, 1866.402]` (3 zero-price rows).

### [T02] First End-to-End LightGBM Baseline & Validated Submission — `DONE`
- `run_id`: `baseline_lgb_v1` (`111` features, `rfm,temporal,catalog`).
- `mean_monthly_ap20 = 0.720702` (Jan `0.732852` / Feb `0.714114` / Mar `0.715139`), `temporal_mar_ap20 = 0.711895`, `p20_pooled = 0.807267`, `roc_auc = 0.846484`, `pr_auc = 0.756365`, `logloss = 0.451246`, `top20_tie_ratio = 0.0`.

### [T03] CatBoost & XGBoost Baseline Anchors + Initial Blend Check — `DONE`
- `baseline_cat_v1`: `mean_monthly_ap20 = 0.718407`, `temporal_mar_ap20 = 0.704723`, `roc_auc = 0.845880`.
- `baseline_xgb_v1`: `mean_monthly_ap20 = 0.720215`, `temporal_mar_ap20 = 0.710968`, `roc_auc = 0.846106`.
- Equal-weight blends (`lgb + cat + xgb`): `prob = 0.721396`, `rank = 0.721082`, **`logit = 0.721653`** (`+0.000951` over LGB, `0.0` ties).

### [T04] Feature Block `sessions_rhythm` — `DONE` (Retained for Ensemble / Pruning in `T04b`)
- Clean, leak-free vectorized implementation (`56` features, 6/6 tests pass including post-cutoff leak test).
- `fe_lgb_sessions_v1` (`167` features): `mean_monthly_ap20 = 0.719820` (`-0.000882`, Jan dipped `-0.0039` due to 56-feature collinearity/overfitting), BUT **Mar OOF `+0.00182` (`0.716959`)** and **`temporal_mar_ap20 = 0.713546` (`+0.001651` — new best temporal holdout!)**.
- Top new features took #1 (`decay_sessions7_hl180`), #2 (`decay_days_hl180`), #4 (`p_alive_empirical`). Blending `0.7 * baseline_lgb_v1 + 0.3 * fe_lgb_sessions_v1` reached **`0.722442` (`+0.001740`)**. Pruning to 14 core features queued in `T04b`.
