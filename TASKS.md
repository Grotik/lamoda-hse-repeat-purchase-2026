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
- **MAJOR BREAKTHROUGH from T09 (`rank_lgb_ms3_v1` + `tuned_lgb_ms3_v1`)**:
  - `tuned_lgb_ms3_v1` set a new single-model record: **`mean_monthly_ap20 = 0.722093`** (`+0.000530` over `lgb_ms3_pricing_v1`), `ap20_pooled = 0.722800`, `temporal_mar_ap20 = 0.710838`.
  - **`rank_lgb_ms3_v1` (`lambdarank`, `NDCG@100` on 500-row cohort queries)** has logit correlation **`0.9202`** with binary GBDTs (vs `0.992–0.999` among binary GBDTs!).
  - When Platt-calibrated into log-odds (`scripts/blend.py --mode cal_logit`) and blended at `w=0.20` with our calibrated probability models, **EVERY SINGLE MONTH jumped simultaneously**:
    - **`mean_monthly_ap20 = 0.725238`** (**`+0.004536` over baseline `0.720702`!**)
    - Jan `0.73817`, Feb `0.72035`, Mar `0.71720`, `ap20_pooled = 0.724995`, `P@20% = 0.8072`, `PR-AUC = 0.758644`!
  - Validated submission saved at `submissions/blend_v2_07252.csv`.
- **Pipeline Upgrades Applied by Architect**:
  - `scripts/blend.py`: added `--mode cal_logit` (leave-one-month-out Platt calibration for OOF + full-train Platt calibration for test) so ranking margins and binary log-odds blend cleanly.
  - `src/models/gbdt.py`: switched `XGBoostModel` default `eval_metric` from `"aucpr"` to smooth `"logloss"` (matching LightGBM early-stopping fix).

---

## Active Queue

## Completed / Reviewed Archive

### [T13] Breakthrough `tempo_cycles` Feature Block + Multi-Family Tree Suite — `DONE`
- **Strategic Direction**: **Trees-only (`LightGBM`, `CatBoost`, `XGBoost`) + Deep EDA & Feature Engineering** (no neural networks). Current Kaggle Public LB = **`0.72383` (#6)** from `submissions/final_sub1_maxcv_07262.csv` (`0.72622` CV). Goal: close the gap toward `Middle = 0.83697`.
- **Pre-step**: Inspect `git status` and commit the reviewed `T12` working tree first before editing files for `T13`.
- **Forensic EDA Hypothesis**:
  - `p_med = gap_median - days_before_scoring` (exact predicted days after `scoring_date` of next periodic order) and `d_med = (days_before_scoring - 14) - gap_median` reveal massive structural cliffs across ALL 3 train cohorts (`Jan`, `Feb`, `Mar`) and identical distributions in `test.csv`:
    - `n_ord in {2, 3}` (all `n_cat`) and `n_ord >= 4 & n_cat_all == 1`: `p_med in (20, 70]` -> **`98%–100.0%` target=1** (`178/178 = 100%` for `n_ord>=4, n_cat==1`), `p_med in [90, 105)` -> **`0%–5%` target=1** (`0/154 = 0.00%` in `[99, 105)`), rebounding to `30%–40%` at `p_med >= 105`.
    - `n_ord >= 4 & n_cat_all >= 2`: `dom_cat_item_share` inside `p_med in (20, 70]` rises monotonically from `55%` (`<0.65`) to `94.1%` (`>0.92`) to `100.0%` (`1.0`); vertical 1-day cliff at `d_med = 0 -> +1` (`+22pp` to `+42pp`, e.g. `0.434 -> 0.853` for `n_ord=11..20`); inside lag band `p_med in [-14, 0]`, `g_med <= 10` is `88.7%` vs `29.9%` for `g_med > 20`.
    - Additional verified domain signals: disjoint active 30-day buckets (`active_m12`: `0.091 -> 0.845`), loyalty tier trajectory (`loy_drop_from_max`, `loy_gain_from_first`), try-on ratio (`items / unique_cat2` per order, inverted-U), exact `product_id` repeat (`0.624` vs `0.311`), and true pre-discount/pre-loyalty `base_price`.
  - **Quick diagnostic check**: Adding this block to 1-seed LightGBM jumped **strict March temporal holdout** from `0.709912` -> **`0.730875` (`+0.020963` AP@20%!!, `PR-AUC +0.01228`, `logloss -0.00664`)**!
- **Deliverables**:
  1. Create `src/features/tempo_cycles.py` implementing `TempoCyclesFeatureBlock` (`name = "tempo_cycles"`) and register it in `src/features/registry.py`. Strictly use `ctx.baskets` and `ctx.orders` (already cutoff-filtered `<= scoring_date - 14d`), output `float32` indexed by `customer_id`, zero forbidden columns, zero duplicate column names with existing blocks (`rfm`, `temporal`, `catalog`, `sessions_core`, `sessions_rhythm`, `pricing_category`, `catalog_deep`, `catalog_deep_num`):
     - **Next-order window alignment**: `p_med` (`g_med - rec_sc`), `d_med` (`rec_cut - g_med`), `p_mean`, `p_q25`, `p_q75`, `p_m3` (`median(gaps[-3:]) - rec_sc`), `p_m5` (`median(gaps[-5:]) - rec_sc`), `p_nz` (`median(gaps[gaps>0]) - rec_sc`), `p_365` (`median(gaps_last_365d) - rec_sc`), `p_2med` (`2*g_med - rec_sc`), `p_3med` (`3*g_med - rec_sc`), `phase_med` (`(rec_sc % g_med) / g_med` when `g_med > 0`), `n_cycles_90` (`90 / (g_med + 1)`).
     - **Window geometry & cliff indicators**: `p_med_abs45` (`|p_med - 45|`), `p_med_dist_core` (distance to `[20, 70]`, `0` inside), `p_med_in_win` (`0 < p_med <= 90`), `p_med_in_core` (`20 < p_med <= 70`), `p_med_in_dead` (`90 <= p_med < 105`), `p_med_in_lag` (`-14 <= p_med <= 0`), `d_med_gt0` (`d_med > 0`), `p_med_over_g_med`, `d_med_over_g_med`, `g_med_x_in_lag` (`g_med` if `p_med_in_lag` else `-1`).
     - **Category purity × `p_med` regime**: `n_cat_all`, `dom_cat_item_share`, `dom_cat_ord_share`, `dom_cat_spend_share`, `cat_hhi`, `is_pure_rule_seg` (`n_ord in {2,3}` or `n_cat_all == 1`), `pure_x_p_med` (`p_med` if pure else `-999`), `pure_x_in_core`, `pure_x_in_dead`, `dom_share_x_in_core`, `dom_ord_share_x_in_core`.
     - **Behavioral / loyalty / try-on / true base-price**: `active_m6`, `active_m12`, `active_m24`, `active_m6_ratio`, `active_m12_ratio`, `loy_last_ord`, `loy_first_ord`, `loy_max_ord`, `loy_drop_from_max`, `loy_gain_from_first`, `loy_nz_ord_share`, `tryon_ratio_mean`, `tryon_ratio_max`, `prod_repeat_cnt`, `has_prod_rep`, `true_bp_mean`, `true_bp_median`, `true_bp_max`, `true_bp_sum`, `true_eff_disc`.
     - Note: Check `FEATURE_REGISTRY` blocks to ensure zero column-name collisions (prefix if any name overlaps!).
  2. Add unit tests in `tests/test_pipeline.py` verifying `tempo_cycles` builds cleanly (including 1-order customers), enforces the 14-day cutoff, and has zero duplicate columns when combined with all clean blocks. Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
  3. Run multi-seed (`--seeds 42,1024,2026`) tree-only experiments with `--use-cache` (NO `cohort_norm`!):
     - Feature set `F_NUM = rfm,temporal,catalog,sessions_core,pricing_category,catalog_deep_num,tempo_cycles`
     - Feature set `F_CAT = rfm,temporal,catalog,sessions_core,pricing_category,catalog_deep,tempo_cycles`
     - `lgb_tc_ms3_v1`: `lightgbm` on `F_NUM`
     - `stage2_top35_tc_ms3_v1`: `lgb_top45` (`--model-param candidate_quantile=0.65`) on `F_NUM`
     - `stage2_top45_tc_ms3_v1`: `lgb_top45` (`--model-param candidate_quantile=0.55`) on `F_NUM`
     - `rank_lgb_tc_ms3_v1`: `lgb_rank` (`--model-param rank_query_size=500 --model-param eval_at=[100]`) on `F_NUM`
     - `xgb_tc_ms3_v1`: `xgboost` on `F_NUM`
     - `cat_tc_ms3_v1`: `catboost` on `F_CAT`
  4. Blend the new `tc` multi-family tree suite (`scripts/blend.py --mode cal_logit` optimizing weights on CV) -> save validated submission `submissions/sub_tc_v1.csv` (verify `validate_submission` passes with `0.0` ties).
- **Acceptance**: Large jump on BOTH `mean_monthly_ap20` and `temporal_mar_ap20` + `pr_auc` + `logloss` vs `T12` champion (`0.72622` CV / `0.71284` temp_mar).
- **Result**
  - Reviewed T12 committed as `1487783`. All 24 unit tests pass. The 54 `float32` features use cutoff-filtered baskets and items only. Both feature stacks passed column uniqueness and leakage checks. The train/test matrices have 75,000/25,000 rows. The most recent included orders in each split are 14 days before scoring.
  - Category purity uses the broad product category. The 365-day gap window requires both orders within the window ending at cutoff. Activity uses cutoff-relative 30-day buckets. Per-order loyalty is the mean item loyalty, and exact product repeats require distinct baskets.
  - Every run used seeds `42,1024,2026`, five cohort-stratified folds, the March temporal check and cached features. The ranker used `query_size=500` and `eval_at=[100]`. The two rerankers shared the identical fold-local Stage 1 fits. Stage 2 was fitted for each candidate quantile.

  | Run | Features | Mean monthly AP@20% | March temporal AP@20% | PR-AUC | Logloss | ROC-AUC | Top-20% ties OOF / test |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `lgb_tc_ms3_v1` | 220 | 0.7382817089654069 | 0.7312143004670012 | 0.7669358070468998 | 0.4446417390179964 | 0.8505390771049728 | 0.0 / 0.0 |
  | `stage2_top35_tc_ms3_v1` | 220 | 0.7403702008964631 | 0.7316443165596795 | 0.7656368905405786 | 0.458196169852422 | 0.8484509239737976 | 0.0 / 0.0 |
  | `stage2_top45_tc_ms3_v1` | 220 | 0.7400585621963459 | 0.7303774017866431 | 0.7664655191740088 | 0.4514267068005963 | 0.849462920937451 | 0.0 / 0.0 |
  | `rank_lgb_tc_ms3_v1` | 220 | 0.7357709030176807 | 0.7274568676483801 | 0.7575166591143783 | 0.500737287279373 | 0.8410838979304728 | 0.00013333333333331865 / 0.0 |
  | `xgb_tc_ms3_v1` | 220 | 0.7384924981904136 | 0.7306444110882304 | 0.766595491250839 | 0.4450552408350141 | 0.8501868531225779 | 0.0003333333333332966 / 0.0 |
  | `cat_tc_ms3_v1` | 226 | 0.7383839751681759 | 0.7273698213273926 | 0.7666884642080127 | 0.44497365012053963 | 0.8503427150048963 | 0.0 / 0.0 |

  All six OOF and test arrays are finite and have the expected shape. Log entries match the recalculated scores to the log's six-decimal precision.

  | Run | January OOF AP@20% | February OOF AP@20% | March OOF AP@20% | Pooled AP@20% | Pooled P@20% |
  |---|---:|---:|---:|---:|---:|
  | `lgb_tc_ms3_v1` | 0.7513526990883485 | 0.7311675219254756 | 0.7323249058823963 | 0.738869231611183 | 0.8137333333333333 |
  | `stage2_top35_tc_ms3_v1` | 0.7530837953785714 | 0.73227913095422 | 0.7357476763565982 | 0.7402656260605341 | 0.8148 |
  | `stage2_top45_tc_ms3_v1` | 0.753682674778715 | 0.7328498515608689 | 0.733643160249454 | 0.7395711317552499 | 0.8142666666666667 |
  | `rank_lgb_tc_ms3_v1` | 0.7511111097064551 | 0.7261086506453469 | 0.7300929487012401 | 0.7359978960742443 | 0.8109333333333333 |
  | `xgb_tc_ms3_v1` | 0.751364115908348 | 0.7332687688026339 | 0.730844609860259 | 0.7389870498638088 | 0.8143333333333334 |
  | `cat_tc_ms3_v1` | 0.7526056586348385 | 0.7330825481325728 | 0.7294637187371165 | 0.7385029604270017 | 0.8132 |

  - Best single on OOF was `stage2_top35_tc_ms3_v1`. Versus `stage2_top35_clean_ms3_v1`, deltas were +0.016836173 mean monthly AP@20%, +0.018803501 March temporal AP@20%, +0.010738090 PR-AUC and -0.011321885 logloss. Its CV AP@20% was +0.014148201 versus the T12 max-CV blend. Best strict March score was `stage2_top35_tc_ms3_v1` at 0.7316443165596795 (+0.018803501 versus T12).
  - The top-45% reranker versus `stage2_top45_sess_clean_ms3_v1` with the same original blocks had deltas of +0.017199653 mean monthly AP@20%, +0.017605350 March temporal AP@20%, +0.009789537 PR-AUC, and -0.007126391 logloss. The original blocks appear in a different order in the T13 stack specified above.
  - Highest-importance new features for `stage2_top35_tc_ms3_v1` were `pure_x_in_core` (9744.626), `p_med_abs45` (4900.646), `p_med_dist_core` (2822.200), `pure_x_p_med` (2769.251), `dom_ord_share_x_in_core` (2615.602).
  - `cal_logit` weights were optimized for mean monthly AP@20% on training OOF predictions, with leave-one-month-out Platt calibration. A simplex search evaluated 275 weight vectors and kept at least 1% per model. Final weights were `lgb_tc_ms3_v1` 7%, `stage2_top35_tc_ms3_v1` 19%, `stage2_top45_tc_ms3_v1` 15%, `rank_lgb_tc_ms3_v1` 26%, `xgb_tc_ms3_v1` 1%, `cat_tc_ms3_v1` 32%.
  - Blend OOF mean monthly AP@20% was 0.7406810084023577 (+0.014459008 versus T12 max-CV and +0.000310808 versus the best T13 single). Equal weights scored 0.7396544395570573. The optimized blend had pooled AP@20% 0.7401911795078043, pooled P@20% 0.8142666666666667, PR-AUC 0.7664029783470275, logloss 0.44608466857124685, ROC-AUC 0.8493589153327754, and OOF ties 0.0. Per-month OOF AP@20% was 2022-01-01 0.7540878747861555, 2022-02-01 0.7340129653835489, 2022-03-01 0.733942185037369. The reported blend CV is measured on the OOF data used for choosing weights.
  - `submissions/sub_tc_v1.csv` passed `src.submission.validate_submission` after CSV readback. All 25,000 IDs matched the sample in order. Scores ranged from 0.03643591934060497 to 0.9915345947707501, with 0.0 top-20% ties.

### [T01]–[T07] Foundation, Baselines, `sessions`, `pricing_category`, `cohort_norm`, `catalog_deep` — `DONE`
- `baseline_lgb_v1`: `0.720702` CV / `0.711895` temp_mar.
- `lgb_ms3_pricing_v1`: `0.721563` CV / `0.758135` PR-AUC / `0.449951` LL.
- `fe_lgb_ms3_cohort_norm_v1`: `0.721818` CV, cut TEST−OOF drift in half (`+0.00565 -> +0.00315`).
- `fe_cat_ms3_catalog_deep_v1`: CatBoost `+0.000591` PR-AUC with native categoricals.

### [T08] `catalog_deep_num` + In-Fold TF-IDF/SVD & Smoothed TE — `DONE` (Retained for Ensemble Diversity)
- Clean, strictly leak-free `src/features/infold.py` (earliest-cutoff SVD basis + inner 5-fold OOF TE; 12/12 tests pass).
- Standalone `fe_lgb_ms3_catnum_v1` (`0.720993`, `AUC=0.847426` best single AUC!) and `fe_lgb_ms3_infold_v1` (`0.719377`) received ~30% and ~8% weight in out-of-month logloss-optimal meta-blend (`LL=0.449657`).

### [T09] `lambdarank` + Tuned Regularized GBDTs — `DONE` (MAJOR BREAKTHROUGH)
- `tuned_lgb_ms3_v1`: **`0.722093` CV (new best single model!)**, `0.722800` pooled, `0.710838` temp_mar.
- `rank_lgb_ms3_v1` (`lambdarank`, 500-row cohort queries, `NDCG@100`): `0.717374` standalone (`corr=0.9202` with binary GBDTs!).
- Platt-calibrated `cal_logit` blend (`submissions/blend_v2_07252.csv`, `w_rank=0.20` + probability backbone): **`mean_monthly_ap20 = 0.725238`** (**`+0.00454` over baseline!**), Jan `0.73817` / Feb `0.72035` / Mar `0.71720`.

### [T10] Multi-Family Rankers & Tuned GBDTs — `DONE`
- Clean `XGBRankModel` and `CatBoostRankModel` wrappers added (16/16 unit tests pass, cohort-pure queries verified).
- `rank_cat_qsm_v1` (`0.71134`, `0.0` ties, `corr=0.879` with `rank_lgb`) and `tuned_lgb_ms3_combo_v1` (`0.72128`, `0.71438` Mar) converged cleanly and boosted `PR-AUC` to `0.75875`.
- `rank_lgb_xendcg_ms3_v1` (`0.4607`, `83.6%` ties) and `rank_xgb_ndcg_ms3_v1` (`0.5864`, `78.3%` ties) collapsed due to premature ~5-tree `NDCG` early stopping — addressed in `T11` (`lambdarank` + `rank:pairwise`/`map@100`).

### [T11] Multi-Stack `LambdaRank`, Two-Stage Top-45% Reranker & `MLP` — `DONE` (MAJOR BREAKTHROUGH)
- Clean, leak-free `TwoStageTopReranker` (`lgb_top45`) and `TabularMLPModel` (`mlp`); 20/20 unit tests pass.
- **`stage2_top45_lgb_ms3_v1`**: **`0.722912` CV (NEW BEST SINGLE MODEL!, `+0.00082`)**, **`0.711274` temporal_mar (`+0.00044`)**, `corr=0.9876`.
- **`rank_lgb_sess_ms3_v1`**: **`0.719146` CV (`+0.00177` over prior ranker!)**, `PR-AUC 0.7486 (+0.0093)`, `0.0` ties.
- `mlp_tabular_ms3_v1` (`0.6082`) and `rank_xgb_pair_ms3_v1` (`0.5936`) dropped cleanly after diagnostic verification.
- Checkpoint ensemble **`submissions/blend_v3_07258.csv`** reached **`mean_monthly_ap20 = 0.725782`** (**`+0.00508` over baseline!**), Jan `0.73894` / Feb `0.71954` / Mar `0.71887`.

### [T12] Drift-Free Final Model Suite & Final 2 Kaggle Submissions — `DONE`
- Clean `candidate_quantile` & `stage2_weight` support in `TwoStageTopReranker`; 21/21 unit tests pass.
- Removing `cohort_norm` boosted `temporal_mar_ap20` on every architecture (`+0.0005` to `+0.0024`):
  - `stage2_top35_clean_ms3_v1`: **`0.723534` CV** / **`0.712841` temp_mar** (new best single model!).
  - `stage2_top45_sess_clean_ms3_v1`: `0.722859` CV / `0.712772` temp_mar / `0.71750` Mar OOF.
  - `stage2_top45_clean_ms3_v1`: `0.722566` CV / `0.711734` temp_mar.
  - `rank_lgb_sess_clean_ms3_v1`: **`0.719336` CV** / **`0.709389` temp_mar (`+0.00241`!)** (new best ranker!).
  - `cat_clean_sess_v1`: `0.717048` CV / `0.705181` temp_mar / `0.84600` AUC (best CatBoost + `catalog_deep`!).
- Final validated Kaggle submissions written and audited:
  - `submissions/final_sub1_maxcv_07262.csv` (`mean_monthly_ap20 = 0.726222`, `ap20_pooled = 0.726306`, `0.0` ties)
  - `submissions/final_sub2_conservative_07255.csv` (`mean_monthly_ap20 = 0.725450`, `P@20% = 0.80827`, `PR-AUC = 0.758586`, `0.0` ties)
