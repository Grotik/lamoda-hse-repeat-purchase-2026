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
- **Best Single Model**: `fe_lgb_ms3_cohort_norm_v1` — **`mean_monthly_ap20 = 0.721818`**, `ap20_pooled = 0.722649`, `p20_pooled = 0.807533` (and cut `TEST - OOF` mean shift nearly in half: `+0.00565 -> +0.00315`!).
- **Best Calibrated Single Model**: `lgb_ms3_pricing_v1` — `mean_monthly_ap20 = 0.721563`, **`PR-AUC = 0.758135`**, **`ROC-AUC = 0.847418`**, **`logloss = 0.449951`**.
- **Current Best Validated Ensemble (`submissions/blend_v1_07231.csv`)**: 5-model diverse logit blend (`lgb_ms3_pricing_v1` 0.30 + `fe_lgb_ms3_cohort_norm_v1` 0.25 + `fe_lgb_sessions_v1` 0.15 + `fe_cat_ms3_catalog_deep_v1` 0.15 + `baseline_xgb_v1` 0.15):
  - **`mean_monthly_ap20 = 0.723082`** (**`+0.002380`** over baseline!), `PR-AUC = 0.758471`, `logloss = 0.449821`.
- **CRITICAL DIAGNOSIS from T07 (`catalog_deep`)**:
  - LightGBM crashed (`0.72156 -> 0.69300`) **ONLY because of raw 4,505-cardinality `last_brand`/`top1_brand` native categoricals** (LightGBM Fisher splits memorized brands with default `cat_smooth=10`).
  - Architect verified on **numeric-only `catalog_deep` (13 numeric cols, dropping the 6 categoricals)** with 1-seed LightGBM: `AUC` improved (`0.847012 -> 0.847087`), `logloss` improved (`0.450509 -> 0.450461`), and **`temporal_mar_ap20` jumped `+0.002216` (`0.708596 -> 0.710812`)**!
  - Meanwhile CatBoost (Ordered Target Statistics) gained `+0.000591 PR-AUC` and `-0.000144 logloss` WITH the categoricals.
  - **Rule**: Use `catalog_deep_num` (13 numeric cols) for LightGBM/XGBoost, and keep `catalog_deep` (with native categoricals) exclusively for CatBoost!

---

## Active Queue

### [T08] `catalog_deep_num` + Leakage-Safe In-Fold TF-IDF/SVD & Smoothed Target Encoding
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T07` (`DONE`)
- **Hypothesis**:
  1. Registering `catalog_deep_num` (13 numeric columns from `CatalogDeepFeatureBlock`, without the 6 high-cardinality categoricals) will capture `brand`/`category2` repeat-propensity & momentum cleanly inside LightGBM and XGBoost.
  2. Adding **strictly in-fold** customer × (`brand`, `category2`) TF-IDF + TruncatedSVD embeddings (`16` dims `category2` + `16` dims `brand`) and **in-fold out-of-fold smoothed Target Encoding** (for `top1_brand`, `last_brand`, `top1_category2`, `last_category2`) will inject rich catalog identity into LightGBM/XGBoost WITHOUT native-categorical brand memorization!
- **Instructions**:
  1. **Add `catalog_deep_num` block**:
     - In `src/features/catalog_deep.py`, add `CatalogDeepNumericFeatureBlock(CatalogDeepFeatureBlock)` (`name = "catalog_deep_num"`) returning ONLY the 13 numeric columns (excluding `top1_*` and `last_*` categoricals). Register `"catalog_deep_num"` in `FEATURE_REGISTRY`.
  2. **Add clean, leakage-safe in-fold feature module `src/features/infold.py`**:
     - Implement an optional `fold_feature_builder` / `InFoldCatalogTransformer` that fits strictly on `(tr_idx)` and transforms `(tr_idx, va_idx, test)` inside EACH CV fold AND inside the March temporal holdout in `src/experiment.py`:
       - **A. In-Fold Smoothed Target Encoding** (4 columns: `te_top1_brand`, `te_last_brand`, `te_top1_category2`, `te_last_category2`):
         - On `tr_idx`: compute out-of-fold smoothed TE using an **inner 5-fold StratifiedKFold** (smoothing `m=50.0` for brand, `m=30.0` for category2) so training rows NEVER see their own target!
         - On `va_idx` and `test`: map full `tr_idx` smoothed TE lookup (unseen values -> `tr_idx` global prior).
       - **B. Customer × `category2` & Customer × `brand` TF-IDF + TruncatedSVD** (`12` dims for `category2`, `16` dims for `brand`, `random_state=42`):
         - Build customer token documents from pre-cutoff `ctx.orders` (strictly `order_date <= cutoff_date`, one token per item; optionally weight recent items or use standard `sublinear_tf=True, min_df=5`).
         - Fit `TfidfVectorizer` + `TruncatedSVD` **strictly on `tr_idx` customers** inside each fold (and inside temporal holdout on Jan+Feb customers!) and `.transform()` `va_idx` and `test` customers — guarantees identical SVD basis between train/val/test AND zero validation/test leakage!
     - Wire an optional CLI flag `--infold-catalog` into `scripts/run_experiment.py` and `src/experiment.py` (default `False` so all existing commands stay 100% backward compatible!).
  3. **Unit tests in `tests/test_pipeline.py`**:
     - Verify `catalog_deep_num` has exactly 13 numeric columns and 0 categorical columns.
     - Verify `InFoldCatalogTransformer` has zero target leakage (changing validation targets does NOT change validation/test TE features; SVD outputs finite aligned columns of exact expected shape).
  4. **Run 3-seed A/B experiments** (`--seeds 42,1024,2026 --use-cache`):
     - Step A (`catalog_deep_num` alone):
       ```powershell
       .\.venv\Scripts\python.exe scripts/run_experiment.py --name fe_lgb_ms3_catnum_v1 --model lightgbm --features rfm,temporal,catalog,pricing_category,catalog_deep_num --seeds 42,1024,2026 --use-cache --notes "add 13-col numeric catalog_deep_num"
       ```
     - Step B (`catalog_deep_num` + `--infold-catalog` TF-IDF/SVD + OOF TE):
       ```powershell
       .\.venv\Scripts\python.exe scripts/run_experiment.py --name fe_lgb_ms3_infold_v1 --model lightgbm --features rfm,temporal,catalog,pricing_category,catalog_deep_num --infold-catalog --seeds 42,1024,2026 --use-cache --notes "add in-fold SVD (cat2+brand) and OOF smoothed TE"
       ```
     - Step C (also check adding `cohort_norm` if Step B beats `lgb_ms3_pricing_v1`!):
       ```powershell
       .\.venv\Scripts\python.exe scripts/run_experiment.py --name fe_lgb_ms3_full_v1 --model lightgbm --features rfm,temporal,catalog,pricing_category,cohort_norm,catalog_deep_num --infold-catalog --seeds 42,1024,2026 --use-cache --notes "full winning feature stack + in-fold SVD/TE"
       ```
  5. Record exact metrics, deltas vs `lgb_ms3_pricing_v1` (`0.721563` CV / `0.710763` temporal_mar / `0.758135` PR-AUC / `0.449951` logloss), and top new features in Result below; set Status to `READY_FOR_REVIEW`.
- **Acceptance**: All tests pass, zero leakage in SVD/TE, clear A/B table across all 4 metrics (`mean_monthly_ap20`, `temporal_mar_ap20`, `pr_auc`, `logloss`).
- **Result**:
  - _Fill in after running_

---

### [T09] AP@20%-Focused Learning-to-Rank (`lambdarank`) + Tuned Regularized LightGBM & XGBoost Diversity
- **Status**: `TODO`
- **Owner**: Codex
- **Depends on**: `T08`
- **Hypothesis**:
  1. Every model so far optimizes global `binary_logloss` across all 100% of customers, whereas competition scoring depends strictly on the **top 20%**. A `LightGBMRankModel` (`lambdarank` with cohort-pure mini-queries of `500` customers and `lambdarank_truncation_level=100` = exact top 20%!) optimizes top-20% ranking directly and adds high diversity to `logloss` ensembles.
  2. Tuning LightGBM regularization (`colsample_bytree=0.5`, `min_child_samples=100`, `learning_rate=0.02`, `num_leaves=31` + an `extra_trees=True` variant) and running 3-seed XGBoost (`max_depth=5`, `colsample_bytree=0.5`, `min_child_weight=50`, `lr=0.02`) on our winning `T08` feature stack should lift both single-model CV and multi-family ensemble CV well past `0.724+`.
- **Instructions**:
  1. **Add `LightGBMRankModel` (`name = "lgb_rank"`) in `src/models/gbdt.py`** and register in `src/models/registry.py`:
     - Pass cohort dates (`scoring_date`) into `fit()` optionally (or keep a clean optional `groups` / `scoring_dates` parameter in `BaseModel.fit` / `run_experiment` with default `None` so all existing models remain backward compatible!).
     - Inside `LightGBMRankModel.fit`: group training rows strictly within the SAME `scoring_date` (NEVER mix cohorts in one query!), shuffle within each cohort with `self.seed`, and partition into mini-queries of size `~500` (last chunk merged if `< 250`). Do the same for `X_val` (or evaluate per-cohort groups).
     - Use `lgb.LGBMRanker(objective="lambdarank", metric="ndcg", eval_at=[100], lambdarank_truncation_level=100, learning_rate=0.02, num_leaves=31, min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_alpha=2.0, reg_lambda=10.0, n_estimators=2500, random_state=self.seed, n_jobs=-1, verbose=-1)` with `early_stopping(100, first_metric_only=True, verbose=False)`.
     - In `predict_proba(X)`: convert raw ranking margins to `(0, 1)` via `scipy.special.expit` (or rank-preserving sigmoid after centering by validation/train median) so scores stay finite in `(0, 1)` and work seamlessly with `validate_submission` and `blend.py` (`rank` / `logit` modes)!
     - Add unit test in `tests/test_pipeline.py` verifying `lgb_rank` trains cleanly on synthetic multi-cohort data, never mixes cohorts in queries, and outputs finite `(0, 1)` scores.
  2. **Run 3-seed diverse models on the best feature stack from `T08`** (use `--seeds 42,1024,2026 --use-cache`):
     - `rank_lgb_ms3_v1`: `--model lgb_rank`
     - `tuned_lgb_ms3_v1`: `--model lightgbm --params '{"learning_rate":0.02,"num_leaves":31,"min_child_samples":100,"colsample_bytree":0.5,"subsample":0.8,"reg_alpha":2.0,"reg_lambda":10.0,"n_estimators":3500}'`
     - `extratrees_lgb_ms3_v1`: `--model lightgbm --params '{"extra_trees":true,"learning_rate":0.02,"num_leaves":63,"min_child_samples":80,"colsample_bytree":0.5,"subsample":0.8,"reg_alpha":2.0,"reg_lambda":10.0,"n_estimators":3500}'`
     - `tuned_xgb_ms3_v1`: `--model xgboost --params '{"learning_rate":0.02,"max_depth":5,"min_child_weight":50,"colsample_bytree":0.5,"subsample":0.8,"reg_alpha":2.0,"reg_lambda":10.0,"n_estimators":3500}'`
  3. Record all metrics and run `scripts/blend.py` (`logit` and `rank`) across the new models + `fe_cat_ms3_catalog_deep_v1`; set Status to `READY_FOR_REVIEW`.
- **Acceptance**: Unit tests pass, `lgb_rank` groups strictly within cohort, all 4 runs logged in `experiments/log.csv` with OOF/preds saved, ensemble OOF reported.
- **Result**:
  - _Fill in after running_

---

## Completed / Reviewed Archive

### [T01]–[T05] Foundation, Baselines & `pricing_category` — `DONE`
- `baseline_lgb_v1`: `0.720702` CV / `0.711895` temporal_mar / `0.451246` LL.
- `baseline_cat_v1`: `0.718407` CV; `baseline_xgb_v1`: `0.720215` CV.
- `fe_lgb_sessions_v1`: `0.719820` CV, **`0.713546` temporal_mar (+0.00165)** — retained for ensemble diversity.
- `pricing_category` (`T05`, 28 cols): accepted into core stack after improving AUC & logloss on all 3 months.

### [T06] Multi-Seed Anchor & `cohort_norm` — `DONE` (Both Retained)
- `lgb_ms3_pricing_v1` (3 seeds, `139` cols): **`0.721563` CV**, `0.710763` temp_mar, **`0.758135` PR-AUC**, **`0.847418` AUC**, **`0.449951` logloss**. Validated submission saved (`submissions/lgb_ms3_pricing_v1.csv`).
- `fe_lgb_ms3_cohort_norm_v1` (3 seeds, `151` cols): **`0.721818` CV (new best single model!)**, `0.722649` pooled AP20, `0.807533` P@20%, cut TEST-OOF mean drift in half (`+0.00565 -> +0.00315`). Cohort isolation verified in unit tests.

### [T07] `catalog_deep` — `DONE` (Numeric Retained for GBDT; Categoricals for CatBoost Only)
- Clean, cohort-local, cutoff-safe implementation (10/10 tests pass).
- Raw 4,505-brand native categoricals caused severe LightGBM split memorization (`0.693001`), while **numeric-only `catalog_deep` (13 cols)** improved LightGBM AUC (`0.847087`), logloss (`0.450461`), and March holdout (`+0.00222` to `0.710812`).
- CatBoost (`fe_cat_ms3_catalog_deep_v1`) improved `PR-AUC (+0.000591)` and `logloss (-0.000144)` with native categoricals.
- 5-model diverse logit blend (`submissions/blend_v1_07231.csv`) reached **`mean_monthly_ap20 = 0.723082`** (`+0.00238` over baseline).
