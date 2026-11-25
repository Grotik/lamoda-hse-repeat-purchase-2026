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

### [T10] Multi-Family Top-20% Rankers (`rank_xendcg`, `xgb_rank`, `cat_rank`) + Strong Feature-Diverse GBDTs
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T09` (`DONE`)
- **Hypothesis**:
  1. Our single `lambdarank` model (`rank_lgb_ms3_v1`) alone jumped the ensemble by **`+0.0018`** (`0.72346 -> 0.72524`) because ranking losses directly focus tree splits on top-20% ordering. Building a **3-family Top-20% Ranking suite** (`LightGBM rank_xendcg`, `XGBoost rank:ndcg`, `CatBoost YetiRank/QuerySoftMax`) will sharpen the top-20% engine across diverse tree architectures and push ensemble CV past **`0.726–0.727+`**!
  2. Re-running 3-seed regularized XGBoost with the fixed smooth `logloss` early stopping (`tuned_xgb_ms3_v2`) and a combined-feature regularized LightGBM (`rfm,temporal,catalog,pricing_category,sessions_core,cohort_norm`) will strengthen the calibrated probability backbone too.
- **Instructions**:
  1. **Add two new cohort-pure ranking wrappers in `src/models/gbdt.py`** and register in `src/models/registry.py` (reusing `_cohort_query_order` from `LightGBMRankModel`, updating `_ranking_fit_kwargs` in `src/experiment.py` to support all ranking models `{"lgb_rank", "xgb_rank", "cat_rank"}`):
     - **`XGBRankModel` (`name = "xgb_rank"`)**:
       - Uses `xgb.XGBRanker(objective="rank:ndcg", eval_metric="ndcg@100", tree_method="hist", learning_rate=0.02, max_depth=5, min_child_weight=40, subsample=0.8, colsample_bytree=0.5, reg_alpha=2.0, reg_lambda=10.0, n_estimators=2500, early_stopping_rounds=100, random_state=self.seed, n_jobs=-1)`.
       - Fits on cohort-pure 500-row queries (`group=groups`, `eval_group=[val_groups]`).
       - `predict_proba(X)`: `np.clip(expit(raw_margins), ...)` finite in `(0, 1)`.
     - **`CatBoostRankModel` (`name = "cat_rank"`)**:
       - Uses `CatBoostRanker(loss_function="QuerySoftMax", eval_metric="NDCG:top=100", iterations=2500, learning_rate=0.04, depth=6, l2_leaf_reg=8.0, random_seed=self.seed, early_stopping_rounds=120, verbose=False, thread_count=-1)`.
       - Builds integer `group_id` arrays from `_cohort_query_order` (each 500-customer cohort-pure query gets a unique `group_id`; pass `Pool(X_tr, y_tr, group_id=tr_gid, cat_features=...)` and `eval_set=Pool(X_va, y_va, group_id=va_gid, cat_features=...)`).
       - `predict_proba(X)`: `np.clip(expit(raw_margins), ...)` finite in `(0, 1)`.
     - Also allow `LightGBMRankModel` to accept custom `query_size` (default `500`) and `eval_at` (default `[100]`) via `self.params` so we can run `rank_xendcg` with `query_size=1000, lambdarank_truncation_level=200, eval_at=[200]`!
  2. **Add unit tests in `tests/test_pipeline.py`** confirming `xgb_rank` and `cat_rank` train cleanly on synthetic multi-cohort data with cohort-pure queries and output finite `(0, 1)` scores. Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
  3. **Run the 5 high-value experiments** (all with `--use-cache`):
     - **A. `rank_lgb_xendcg_ms3_v1`** (LightGBM `rank_xendcg`, 3 seeds, `query_size=1000`, `eval_at=[200]`, on `rfm,temporal,catalog,pricing_category,sessions_core,cohort_norm`):
       ```powershell
       .\.venv\Scripts\python.exe scripts/run_experiment.py --name rank_lgb_xendcg_ms3_v1 --model lgb_rank --features rfm,temporal,catalog,pricing_category,sessions_core,cohort_norm --seeds 42,1024,2026 --params '{"objective":"rank_xendcg","query_size":1000,"eval_at":[200],"lambdarank_truncation_level":200,"learning_rate":0.02,"num_leaves":31,"min_child_samples":80,"colsample_bytree":0.5,"reg_alpha":2.0,"reg_lambda":10.0}' --use-cache --notes "LightGBM rank_xendcg 1000-row cohort queries on enriched stack"
       ```
     - **B. `rank_xgb_ndcg_ms3_v1`** (XGBoost `rank:ndcg`, 3 seeds, on `rfm,temporal,catalog,pricing_category,sessions_core,cohort_norm`):
       ```powershell
       .\.venv\Scripts\python.exe scripts/run_experiment.py --name rank_xgb_ndcg_ms3_v1 --model xgb_rank --features rfm,temporal,catalog,pricing_category,sessions_core,cohort_norm --seeds 42,1024,2026 --use-cache --notes "XGBoost rank:ndcg 500-row cohort queries"
       ```
     - **C. `rank_cat_qsm_v1`** (CatBoost `QuerySoftMax`, seed `42` — or 3 seeds if fast `<3 min` per seed — on `rfm,temporal,catalog,pricing_category,sessions_core,cohort_norm`):
       ```powershell
       .\.venv\Scripts\python.exe scripts/run_experiment.py --name rank_cat_qsm_v1 --model cat_rank --features rfm,temporal,catalog,pricing_category,sessions_core,cohort_norm --seed 42 --use-cache --notes "CatBoost QuerySoftMax cohort ranker"
       ```
     - **D. `tuned_xgb_ms3_v2`** (3-seed XGBoost with fixed smooth `logloss` ES on `rfm,temporal,catalog,pricing_category,cohort_norm`):
       ```powershell
       .\.venv\Scripts\python.exe scripts/run_experiment.py --name tuned_xgb_ms3_v2 --model xgboost --features rfm,temporal,catalog,pricing_category,cohort_norm --seeds 42,1024,2026 --params '{"learning_rate":0.02,"max_depth":5,"min_child_weight":40,"colsample_bytree":0.5,"subsample":0.8,"reg_alpha":2.0,"reg_lambda":10.0,"n_estimators":3500}' --use-cache --notes "3-seed XGBoost with smooth logloss ES"
       ```
     - **E. `tuned_lgb_ms3_combo_v1`** (3-seed regularized LightGBM on `rfm,temporal,catalog,pricing_category,sessions_core,cohort_norm,catalog_deep_num` — combining all winning numeric blocks):
       ```powershell
       .\.venv\Scripts\python.exe scripts/run_experiment.py --name tuned_lgb_ms3_combo_v1 --model lightgbm --features rfm,temporal,catalog,pricing_category,sessions_core,cohort_norm,catalog_deep_num --seeds 42,1024,2026 --params '{"learning_rate":0.02,"num_leaves":31,"min_child_samples":100,"colsample_bytree":0.45,"subsample":0.8,"reg_alpha":2.0,"reg_lambda":10.0,"n_estimators":3500}' --use-cache --notes "3-seed regularized LGB on full winning numeric combo"
       ```
  4. Evaluate a `cal_logit` blend via `scripts/blend.py --mode cal_logit` combining the best probability models (`tuned_lgb_ms3_v1`, `tuned_lgb_ms3_combo_v1`, `lgb_ms3_pricing_v1`, `fe_lgb_ms3_cohort_norm_v1`, `fe_lgb_sessions_core_v1`, `tuned_xgb_ms3_v2`, `fe_cat_ms3_catalog_deep_v1`) + the new rankers (`rank_lgb_ms3_v1`, `rank_lgb_xendcg_ms3_v1`, `rank_xgb_ndcg_ms3_v1`, `rank_cat_qsm_v1`).
  5. Record all metrics and blend OOF in Result below; set Status to `READY_FOR_REVIEW`.
- **Acceptance**: Unit tests pass, all 5 runs logged with OOF/preds saved, `cal_logit` ensemble beats `0.725238`.
- **Result**:
  - _Fill in after running_

---

### [T11] Non-Tree Diversity: Regularized Neural MLP / Sequence Model + Final Nested-CV Meta-Ensemble
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T10`
- **Goal**: Add genuine non-tree diversity (PyTorch Tabular ResNet + Order-Sequence GRU on GTX 1650, OR scikit-learn Quantile+MLP/Logistic+TF-IDF if torch install is skipped) + out-of-month nested ensemble weight optimization & final 2 Kaggle submission candidates (1 max-CV ensemble + 1 conservative/drift-protected ensemble).
- **Instructions**: _Architect will finalize exact spec after reviewing T10 results._

---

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
