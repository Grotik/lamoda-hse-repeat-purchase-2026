# TASKS.md — Shared Handoff Board (Architect ↔ Codex)

Shared task queue for coordinating work on **Lamoda HSE Repeat Purchase 2026**.

## Status Legend
- `TODO` — Ready for Codex to pick up (take the first `TODO` task unless user specifies another).
- `IN_PROGRESS` — Currently being implemented/run.
- `READY_FOR_REVIEW` — Implemented, tested, and logged in `experiments/log.csv`; waiting for Architect review (`git diff`, leakage check, error analysis).
- `DONE` — Reviewed and accepted.
- `REVERTED` — Did not pass acceptance policy (`mean_monthly_ap20` + `temporal_mar_ap20`); code reverted, result kept in `experiments/log.csv`.

---

## Architect Insights (from T01/T02 Deep-Dive & Error Analysis)
1. **Clean data**: 1,213,206 item rows, 564,710 products, 0 nulls, 0 future-lag leaks, 0 customers with 0 orders. `discount_percent` in `[0, 81]`, `loyalty_percent` in `[0, 56]` (both `0..100` scale). `paid_price` is normalized (`[0.0, 1866.4]`, median `24.94`).
2. **Top-20% False Positive diagnosis (CRITICAL)**: Inside the Top-20% (`precision = 0.8073`), True Positives have `gap_min = 19.6d` whereas False Positives have `gap_min = 9.5d` (`z = +0.191`). Customers placing clustered/split orders in a single burst look artificially frequent to raw `n_orders`/`decay_orders`. **Action**: build de-bursted shopping-session features (`T04`).
3. **March 2022 macro shock in `2022-04-01` test cohort (CRITICAL)**: In the last 30d before cutoff (`Feb 16 – Mar 18, 2022`), test cohort orders jumped `+45%` (`27.4k` vs `~19k`), active customers `+50%` (`9.4k` vs `~6.3k`), `mean_price +20%` (`51.4` vs `42.7`), `mean_disc -10pp` (`20.5%` vs `30.8%`). **Action**: add strictly within-cohort rank-percentile/z-score normalization (`T06`) and monitor `temporal_mar_ap20` closely.
4. **Catalog structure**: Only `7` top-level `category` values (`CLOTHES`, `FOOTWEAR`, `ACCESSORIES`, `PERFUME & BEAUTY`, `HOME`, etc.), `103` `category2`, `4505` `brand`, `3` `gender_product` (`WOMEN`, `MEN+UNISEX`, `KIDS`).

---

## Active Queue

### [T03] CatBoost & XGBoost Baseline Anchors + Initial Blend Check
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T02` (`DONE`)
- **Goal**: Establish 3-family baseline scores on identical `rfm,temporal,catalog` cached features and verify initial ensemble gain.
- **Instructions**:
  1. Run:
     ```powershell
     .\.venv\Scripts\python.exe scripts/run_experiment.py --name baseline_cat_v1 --model catboost --features rfm,temporal,catalog --use-cache --notes "catboost baseline anchor"
     .\.venv\Scripts\python.exe scripts/run_experiment.py --name baseline_xgb_v1 --model xgboost --features rfm,temporal,catalog --use-cache --notes "xgboost baseline anchor"
     ```
  2. Run `.\.venv\Scripts\python.exe scripts/blend.py --runs baseline_lgb_v1,baseline_cat_v1,baseline_xgb_v1 --mode prob` (and repeat for `--mode rank` and `--mode logit`).
  3. Record all metrics in the Result block below and set Status to `READY_FOR_REVIEW`.
- **Acceptance**: Both runs logged in `experiments/log.csv` with OOF/preds saved; blend OOF reported.
- **Result**:
  - _Fill in after running_

---

### [T04] Feature Block `sessions_rhythm` — De-bursted Shopping Sessions, Multi-Scale Decay & BG/NBD Proxies
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T02` (`DONE`)
- **Hypothesis**: Collapsing same-day and <=7d/<=14d burst/split orders into distinct shopping episodes will directly reduce Top-20% false positives caused by one-off shopping binges (`gap_min` FP=9.5d vs TP=19.6d) and strengthen our #1 signal family (`decay_orders` + `recency/gap`).
- **Instructions**:
  1. Create `src/features/sessions_rhythm.py` implementing `SessionsRhythmFeatureBlock` (`name = "sessions_rhythm"`) and register it in `src/features/registry.py`.
  2. Vectorized implementation (no slow Python loops over 100k customers; use numpy/pandas groupby + shift/cumsum on sorted `ctx.baskets`):
     - **Unique order dates**: collapse `ctx.baskets` to distinct `(customer_id, order_date)` rows:
       - `n_order_days`, `orders_per_order_day`, `same_day_order_share` (fraction of baskets sharing a date with another basket).
     - **Shopping episodes (sessions)**: on sorted `ctx.baskets`, start a new 7-day session whenever `gap_days > 7` (and separately a 14-day session whenever `gap_days > 14`):
       - `n_sessions_7d`, `n_sessions_14d`, `orders_per_session_7d`, `orders_per_session_14d`.
       - `burst_order_share_3d`, `burst_order_share_7d` (fraction of inter-order gaps `<= 3` / `<= 7` days).
       - Session-7d multi-window counts (`sessions7_30d/60d/90d/180d/365d`) and smooth exponential decay (`decay_sessions7_hl{30,60,90,180,365}` + `decay_days_hl{60,180}` + `decay_orders_hl60` and `decay_orders_hl270`).
       - Session-7d inter-session gaps: `s7_gap_mean`, `s7_gap_median`, `s7_gap_std`, `s7_gap_min`, `s7_gap_max`, `s7_gap_last`, `s7_gap_cv`, `recency_over_s7_gap_mean`, `recency_over_s7_gap_median`, `recency_minus_s7_gap_mean`, `recency_zscore_s7_gap`.
     - **Fine-grained last-N sequence & acceleration** (on unique order dates):
       - `last1_days_ago` .. `last5_days_ago` (NaN if fewer than k order days), `last_day_gap_1` .. `last_day_gap_3`, `day_gap_diff_1_2` (`last_day_gap_1 - last_day_gap_2`), `day_gap_ratio_1_2`.
     - **Active calendar consistency**:
       - `active_weeks_all`, `active_weeks_180d`, `active_months_90d`, `active_months_180d`, `active_months_365d`, `active_month_density` (`active_months / (tenure_days/30 + 1)`).
       - `months_since_last_order_month` and `recent_active_month_streak` (consecutive calendar months with >=1 order ending at cutoff month or cutoff-1 month).
     - **BG/NBD / Survival analytical proxies**:
       - `tx_rate_per_90d = n_sessions_7d / ((tenure_days + 30.0) / 90.0)`
       - `p_alive_empirical = 1.0 / (1.0 + np.power(np.maximum(recency_days, 1.0) / np.maximum(tenure_days + 1.0, 1.0), np.maximum(n_sessions_7d, 1.0)))` (clip exponent to `<= 20` to avoid overflow/underflow)
       - `expected_90d_poisson = p_alive_empirical * (1.0 - np.exp(-tx_rate_per_90d))`
       - `gamma_hazard_90d`: using `(s7_gap_mean, s7_gap_std)` or exponential fallback `1 - exp(-90 / (s7_gap_mean + 1))` multiplied by `p_alive_empirical`.
  3. Add unit test coverage in `tests/test_pipeline.py` (confirming `sessions_rhythm` builds cleanly with zero NaN/Inf issues in CV and correctly collapses same-day / 7-day bursts).
  4. Run tests (`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`), then run A/B experiment vs `baseline_lgb_v1`:
     ```powershell
     .\.venv\Scripts\python.exe scripts/run_experiment.py --name fe_lgb_sessions_v1 --model lightgbm --features rfm,temporal,catalog,sessions_rhythm --use-cache --notes "add sessions_rhythm block"
     ```
  5. Record exact delta vs `baseline_lgb_v1` (`0.720702` CV / `0.711895` temporal_mar) and top new features in Result below; set Status to `READY_FOR_REVIEW`.
- **Acceptance**: Both `mean_monthly_ap20` and `temporal_mar_ap20` improve over `baseline_lgb_v1`, tests pass, zero leakage.
- **Result**:
  - _Fill in after running_

---

### [T05] Feature Block `pricing_category` — 7-Category Mix, Reconstructed Full Price & Loyalty Dynamics
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T04`
- **Hypothesis**: Explicit per-category (`CLOTHES`, `FOOTWEAR`, `PERFUME & BEAUTY`, `HOME`, `ACCESSORIES`, etc.) shares/recencies, true pre-discount prices (`0..100` scale verified in EDA), cohort-causal relative price vs `category2` median, and loyalty-tier trajectory add orthogonal assortment and VIP-status signal to pure RFM/rhythm.
- **Instructions**:
  1. Create `src/features/pricing_category.py` implementing `PricingCategoryFeatureBlock` (`name = "pricing_category"`) and register it in `src/features/registry.py`.
  2. Features (all strictly from `ctx.orders` / `ctx.baskets`, zero future leakage):
     - **All 7 `category` shares & recencies**: item share, spend share, and `days_since_last_<cat>` (or `has_<cat>_180d`) for every `category` value. Normalize column names safely (`re.sub(r"[^a-z0-9]+", "_", val.lower()).strip("_")`).
     - **Reconstructed full price** (`discount_percent` is `0..100`):
       - `full_price = paid_price / np.clip(1.0 - discount_percent / 100.0, 0.05, 1.0)`
       - `discount_amount = full_price - paid_price`
       - Customer `mean/max/sum` of `full_price`, `total_discount_saved`, `effective_discount_rate = 1 - sum(paid_price) / (sum(full_price) + 1e-5)`.
     - **Cohort-causal relative price vs `category2`**:
       - Compute median `paid_price` per `(scoring_date, category2)` using ONLY `ctx.orders` of that `scoring_date` (strictly `<= cutoff_date` — NEVER pool across scoring dates!). Wait: also check fallback to overall pre-cutoff if needed, or per `scoring_date` median directly.
       - Compute `item_rel_price = paid_price / (cat2_median_price + 1e-3)` and aggregate `mean`, `std`, `last_order` per customer (budget vs premium buyer within their chosen categories!).
     - **Loyalty & discount dynamics** (`loyalty_percent` is `0..100`):
       - `loyalty_mean_90d`, `loyalty_mean_365d`, `loyalty_trend_90_365`, `loyalty_max_minus_mean`, `loyalty_ge10_order_share`, `loyalty_ge15_order_share`, `loyalty_ge20_order_share`, `days_since_last_loyalty_order`.
       - `heavy_discount_share_30` (`discount_percent >= 30`), `heavy_discount_share_50` (`discount_percent >= 50`), `discount_mean_90d`, `discount_trend_90_365`.
     - **Basket trend**: `aov_last3_mean`, `aov_last3_over_all`, `items_last3_mean`, `items_last3_over_all`, `zero_price_item_count`.
  3. Run unit tests + A/B experiment on LightGBM (cumulative on top of kept blocks from `T04`):
     ```powershell
     .\.venv\Scripts\python.exe scripts/run_experiment.py --name fe_lgb_pricing_cat_v1 --model lightgbm --features rfm,temporal,catalog,sessions_rhythm,pricing_category --use-cache --notes "add pricing_category block"
     ```
  4. Log delta vs previous best in Result block and set Status to `READY_FOR_REVIEW`.
- **Acceptance**: Improves `mean_monthly_ap20` without degrading `temporal_mar_ap20`; strictly cohort-causal stats.
- **Result**:
  - _Fill in after running_

---

### [T06] Feature Block `cohort_norm` — Within-Cohort Rank-Percentile & Z-Score Stabilization
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T05`
- **Hypothesis**: Because `2022-04-01` experienced a strong March 2022 panic-buying & price/discount shock (`orders_30d +45%`, `mean_price +20%`, `mean_disc -10pp`), adding strictly within-`scoring_date` rank-percentiles (`pct=True`) for top drifting/RFM/session features will stabilize rankings across cohorts and improve `temporal_mar_ap20` and leaderboard transfer.
- **Instructions**:
  1. Implement `cohort_norm` cleanly — note: because `cohort_norm` normalizes columns produced by other blocks within each `scoring_date`, either:
     - compute the ~20 core metrics inside `CohortNormFeatureBlock` directly from `ctx.baskets`/`ctx.orders` grouped by `scoring_date` (clean, self-contained, zero block-order coupling!), computing `.groupby(DATE_COL)[col].rank(pct=True)` and within-cohort z-score for: `recency_days`, `n_orders`, `orders_30d`, `orders_90d`, `orders_180d`, `orders_365d`, `spend_30d`, `spend_90d`, `spend_365d`, `decay_orders_hl30`, `decay_orders_hl90`, `decay_orders_hl180`, `decay_orders_hl365`, `mean_item_price`, `mean_discount`, `last_order_discount`, `mean_loyalty`, `last_order_loyalty`.
     - Verify strictly that each `scoring_date` is ranked ONLY against customers with the exact same `scoring_date` (zero leakage between cohorts, identical behavior on `2022-04-01` test cohort of 25k rows!).
  2. Run unit tests + A/B experiment on LightGBM (`fe_lgb_cohort_norm_v1`), compare `mean_monthly_ap20` AND especially `temporal_mar_ap20`!
  3. Record Result and set Status to `READY_FOR_REVIEW`.
- **Acceptance**: Improves or preserves `mean_monthly_ap20` AND improves `temporal_mar_ap20` (and inspect test vs OOF prediction distribution alignment!).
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
- Validated submission saved at `submissions/baseline_lgb_v1.csv` (ready for first Kaggle LB sanity upload!).
