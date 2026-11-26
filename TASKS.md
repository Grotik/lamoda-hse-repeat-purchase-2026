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
