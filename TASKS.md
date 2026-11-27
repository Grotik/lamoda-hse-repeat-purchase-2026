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

### [T15] Drift-Free Cleanup (`AdvAUC 0.995 -> 0.665`) + Exact `(-15, +105)` Boundary + Shared In-Fold `(customer, category)` Pair Sub-Model (`+0.015` March!) — `DONE`
- **Pre-step**: Inspect `git status` and commit the reviewed `T14` working tree first (`src/features/cat_cycles.py`, `src/features/registry.py`, `tests/test_pipeline.py`, `experiments/log.csv`, `TASKS.md`, `T14` importance CSVs) before modifying files for `T15`.
- **Forensic EDA Round-3 Breakthroughs (Trees-Only, All Verified on Strict Future March `Jan+Feb -> Mar`)**:
  1. **Caught Severe Train-vs-Test Drift in `catalog_deep_num` (`Adversarial AUC = 0.9954 -> 0.6645`)**:
     - `T14` 369 cols had Train-vs-Test Adversarial AUC = `0.9954` caused 100% by cohort-local floating-point aggregates in `catalog_deep_num` (`groupby(DATE_COL)` in `src/features/catalog_deep.py`, same fingerprint leak as `cohort_norm` — a major driver of the `0.7643` CV vs `0.7482` April LB gap!).
     - Dropping `catalog_deep_num` (`F_CLEAN = rfm,temporal,catalog,sessions_core,pricing_category,tempo_cycles,cat_cycles`, `356` cols) slashed Train-vs-Test Adversarial AUC from **`0.9954` → `0.6645`** AND improved 1-seed March `L63` from `0.7568` → **`0.759019`** (`logloss = 0.44288`)!
     - For `CatBoost`, keep only the 6 drift-free native string categorical columns (`catalog_cats`) without the 13 drifting cohort-local numeric columns.
  2. **Exact Symmetric Boundary `(-15.0, +105.0)` & `dmed >= 1.0` (Half-Integer Bug Fix)**:
     - Half-integer analysis (`even` number of gaps -> `d_med = +0.5`, `p_med = -14.5`) proved that `d_med == +0.5` is STILL on the LOW side (`y = 0.5155`, `T14 resid = -0.1248` overall, `-0.0779` per category), while `d_med == +1.0` (`p_med == -15.0`) jumps to `y = 0.7812` (`+26pp`!).
     - Therefore the exact symmetric zone is **`p_med > -15.0` and `p_med < 105.0`** (`-(LAG_DAYS + 1)` to `90 + 15`), and the exact cliff indicator is **`d_med >= 1.0`** (`p_med <= -15.0`), NOT `d_med > 0` / `p_med >= -14`.
  3. **Shared Nested In-Fold `(customer_id, category)` Pair Sub-Model (`+0.01463` on Strict Future March!)**:
     - A flat 356-col customer tree struggles to compose the exact non-monotonic 5-regime curve across all 7 categories simultaneously.
     - Training a **shared `(customer_id, category)` LightGBM strictly inside each outer fold** (with **5-fold customer-grouped inner StratifiedKFold** to produce leak-free OOF `p_pair` for outer `tr_idx`, and averaging the 5 inner models for outer `va_idx`/`test`) delivered a massive jump on strict future March (`Jan+Feb -> Mar`, 1-seed `L63`):
       - `F_CLEAN` (`356` cols): `mar_ap20 = 0.759019`, `PR-AUC = 0.772456`, `ROC-AUC = 0.849443`, `logloss = 0.442877`.
       - **`F_CLEAN + infold_pair` (`372` cols)**: **`mar_ap20 = 0.773653` (`+0.01463`!!)**, **`PR-AUC = 0.779162` (`+0.00671`)**, **`ROC-AUC = 0.851844` (`+0.00240`)**, **`logloss = 0.438214` (`-0.00466`)**!
       - Even standalone `pair_p_min` alone (just 30 pair features!) scored `0.763473` on March, beating all 369 features of `T14`!
     - **CRITICAL ABLATION CONSTRAINT (DO NOT VIOLATE)**: The pair model MUST use ONLY **4 minimal customer context features** (`ov_nord, ov_ncat, ov_rec, ov_pmed`) + `2` relative ratios (`cnt_share, rec_diff`). Passing 25 heavy customer features made `p_pair` constant across categories and dropped March from `0.7737` down to `0.7621`! Passing `0` customer features dropped March to `0.7598`. Keep the pair feature list strictly minimal as specified below.
- **Deliverables**:
  1. **Exact `(-15, +105)` Boundary Fix + Drift-Free `catalog_cats` Block**:
     - In `src/features/tempo_cycles.py`: fix `in_lag = p_med.gt(-15.0) & p_med.le(0.0)`, add `p_med_in_z15 = p_med.gt(-15.0) & p_med.lt(105.0)` and `d_med_ge1 = d_med.ge(1.0)` (keeping `d_med_gt0` for backward test compatibility or updating unit test cleanly).
     - In `src/features/cat_cycles.py`: update `_in_zone(phase)` to `phase.gt(-(LAG_DAYS + 1)) & phase.lt(105)`, `in_lag` to `pmed.gt(-(LAG_DAYS + 1)) & pmed.le(0)`, and `dgt0` (or add `dge1` and update `dgt0` semantics consistently) to **`dmed.ge(1.0)`** across both order-ID and unique-date views, and clear stale `cache/*.parquet` files so updated blocks rebuild cleanly!
     - In `src/features/catalog_deep.py` & `src/features/registry.py`: add a drift-free `CatalogCatsFeatureBlock` (`name = "catalog_cats"`) emitting ONLY the 6 native string categorical columns (dominant `brand`, `category`, `category2`, `gender_product`, last-basket `brand`, `category2`) with ZERO `groupby(DATE_COL)` numeric aggregates.
  2. **Implement `src/features/infold_pair.py` (`InFoldCategoryPairTransformer`)**:
     - Initialized with `(targets_df, orders_df, products_df, lag_days=LAG_DAYS, n_inner_splits=5, seed=42, cache_dir: Path | None = None)`.
     - Calls `prepare_customer_orders(..., lag_days=lag_days)` ONCE to guarantee strict `order_date <= scoring_date - 14d` across all train + test customers.
     - Precomputes the `(customer_id, category)` pair table ONCE (all `(customer_id, category)` rows with `cnt >= 1`, `float32`) with ONLY these exact minimal features (~34 cols):
       - Order-ID per-`(customer_id, category)` stats: `cnt` (`nunique` of `order_id` in category, using chronologically sorted `(customer_id, category, order_id)` events), `ucnt` (`nunique` of `order_date`), `rec` (`min(days_before_scoring)`), `first` (`max(days_before_scoring)`), `gmed`, `gmean`, `gstd`, `glast` (last gap), `g365` (median gap where prev `days_before_cutoff <= 365`), `sp_sum` (`sum(paid_price)`), `ni_sum` (`count` of items).
       - Unique-date per-`(customer_id, category)` stat: `ugmed` (median gap across deduplicated `(customer_id, category, order_date)`).
       - Phase & exact `(-15, +105)` boundary features: `pmed = gmed - rec`, `dmed = (rec - LAG_DAYS) - gmed`, `upmed = ugmed - rec`, `udmed = (rec - LAG_DAYS) - ugmed`, `pmean = gmean - rec`, `p365 = g365 - rec`, `p2med = 2*gmed - rec`, `dist45 = |pmed - 45|`, `dist_core = |pmed - clip(pmed, 20, 70)|`, `in_z15 = (pmed > -15) & (pmed < 105)`, `u_in_z15 = (upmed > -15) & (upmed < 105)`, `in_core = (pmed > 20) & (pmed <= 70)`, `in_dead = (pmed >= 90) & (pmed < 105)`, `in_lag15 = (pmed > -15) & (pmed <= 0)`, `dge1 = (dmed >= 1.0)`, `udge1 = (udmed >= 1.0)`, `cat_code` (deterministic integer code over sorted category vocabulary).
       - Minimal customer context (STRICTLY ONLY these 4 + 2 relative cols): `ov_nord`, `ov_ncat`, `ov_rec`, `ov_pmed`, `cnt_share = cnt / ov_nord`, `rec_diff = rec - ov_rec`.
     - `build_fold(train_ids, y_train, *score_ids) -> tuple[pd.DataFrame, ...]`:
       - Maps `train_ids` -> `y_train` strictly inside the outer fold.
       - Splits **unique `train_ids` customers** with `StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed)` so ALL `(customer_id, category)` rows of a customer stay strictly in the same inner fold (zero customer leakage!).
       - Trains `LGBMClassifier(objective="binary", learning_rate=0.03, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, n_estimators=1500, random_state=self.seed + k, n_jobs=6, verbose=-1)` with `early_stopping(80)` on each inner fold's held-out customer pairs.
       - Produces leak-free inner-OOF `p_pair` for `train_ids` and averages the 5 inner models' predictions for each `*score_ids` (`va_idx`, `test_df`).
       - Aggregates `p_pair` (`p = clip(p_pair, 1e-6, 1 - 1e-6)`, `z = logit(p)`) to customer level (`16` `float32` cols, indexed by `customer_id`, reindexed to each requested ID sequence):
         - `pair_p_min`, `pair_p_min2` (2nd smallest `p`, fallback `pair_p_min` when 1 cat), `pair_p_max`, `pair_p_mean`, `pair_p_std` (`0.0` when 1 cat), `pair_p_range` (`max - min`),
         - `pair_logit_min`, `pair_logit_max`, `pair_logit_mean`, `pair_logit_sum`,
         - `pair_logp_sum` (`sum(log(p))`), `pair_log1m_sum` (`sum(log(1 - p))`),
         - `pair_dom_p` (`p` of dominant category: max `cnt`, tie-break min `rec`, lexical `category`),
         - `pair_rec_p` (`p` of most-recent category: min `rec`, tie-break max `cnt`, lexical `category`),
         - `pair_rep_p_min`, `pair_rep_p_mean` (`min`/`mean` of `p` restricted to repeated categories `cnt >= 2`, `NaN` when none).
       - Optional disk caching when `cache_dir` is provided: key on deterministic SHA256 hash of `(train_ids, y_train, score_ids, config_version)` so all 7 outer models share the exact same fold-local leak-free pair features without recomputing 7×!
  3. **Wire `--infold-pair` into `src/experiment.py` & `scripts/run_experiment.py`**:
     - Add optional `infold_pair: InFoldCategoryPairTransformer | None = None` to `run_experiment()` (preserving `infold_catalog` for full backward compatibility).
     - Compute `fold_pair_features[fold_idx]` once per outer fold (shared across all `--seeds` in that run), AND compute cleanly on the March temporal holdout (`tr_t_idx -> va_t_idx`) using ONLY Jan+Feb labels!
     - Append `"infold_pair"` to `log_row["feature_blocks"]` when enabled.
     - Add `--infold-pair` CLI flag in `scripts/run_experiment.py` (passing `cache_dir=PATHS.cache_dir / "infold_pair" if args.use_cache else None`).
  4. **Unit Tests (`tests/test_pipeline.py`)**:
     - Test exact `(-15, +105)` half-integer boundary (`d_med = 0.5` -> `in_zone=True, dge1=False`; `d_med = 1.0` -> `in_zone=False, dge1=True`).
     - Test `catalog_cats` emits only the 6 string categorical columns and zero numeric cohort-local aggregates.
     - Test `InFoldCategoryPairTransformer`: (a) 14-day cutoff enforcement (mutating orders after `scoring_date - 14d` produces identical outputs); (b) zero outer-fold label leakage (mutating `va_idx` labels has zero effect on `va_idx` features, and test features depend only on `tr_idx` labels); (c) sparse 1-order/1-category customers produce finite non-NaN main `pair_*` outputs; (d) `run_experiment(..., infold_pair=...)` smoke test passes.
     - Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` — all tests must pass!
  5. **Run Drift-Free Multi-Seed (`--seeds 42,1024,2026`) Tree-Only Suite (`NO cohort_norm`, `NO catalog_deep_num`)**:
     - Clean numeric stack: `F_CLEAN = rfm,temporal,catalog,sessions_core,pricing_category,tempo_cycles,cat_cycles` (`356` base cols + `16` `infold_pair` = `372` cols, `AdvAUC ~ 0.665`!).
     - Clean CatBoost stack: `F_CLEAN_CAT = rfm,temporal,catalog,sessions_core,pricing_category,catalog_cats,tempo_cycles,cat_cycles` (`362` base cols + `16` `infold_pair` = `378` cols).
     - Clear old `cache/` first, then run with `--use-cache --infold-pair --seeds 42,1024,2026`:
       1. `lgb_pair_l63_ms3_v1`: `lightgbm` (`{"num_leaves": 63, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.025, "reg_alpha": 1.0, "reg_lambda": 5.0}`) on `F_CLEAN`
       2. `lgb_pair_l31_ms3_v1`: `lightgbm` (`{"num_leaves": 31, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.025, "reg_alpha": 1.0, "reg_lambda": 5.0}`) on `F_CLEAN`
       3. `stage2_top35_pair_ms3_v1`: `lgb_top45` (`{"candidate_quantile": 0.65, "stage1_params": {"num_leaves": 63, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.025, "reg_alpha": 1.0, "reg_lambda": 5.0}, "stage2_params": {"num_leaves": 63, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.02, "reg_alpha": 1.0, "reg_lambda": 5.0}}`) on `F_CLEAN`
       4. `stage2_top45_pair_ms3_v1`: `lgb_top45` (same as above with `"candidate_quantile": 0.55`) on `F_CLEAN`
       5. `xgb_pair_ms3_v1`: `xgboost` on `F_CLEAN`
       6. `cat_pair_ms3_v1`: `catboost` on `F_CLEAN_CAT`
       7. `rank_lgb_pair_ms3_v1`: `lgb_rank` (`{"query_size": 500, "eval_at": [100], "num_leaves": 63, "min_child_samples": 60, "colsample_bytree": 0.6}`) on `F_CLEAN`
  6. **Blend & Validate Submission**:
     - Blend the 7 `T15` multi-family tree models via `scripts/blend.py --mode cal_logit` -> save validated submission **`submissions/sub_pair_v1.csv`**. Verify `src.submission.validate_submission` passes with `0.0` ties and report both equal-weight and tuned-weight OOF CV (plus check Adversarial AUC of `F_CLEAN` train vs test if convenient).
- **Acceptance**:
  - Major improvement over `T14` (`0.76350` best single CV / `0.76434` blend CV / `0.76013` best March) on BOTH **`mean_monthly_ap20` (expected `~0.778–0.786+`)** AND **`temporal_mar_ap20` (expected `~0.772–0.778+`)**, plus clear gains in **`pr_auc`** and **`logloss`**, with `0.0` ties and zero train/test cohort-fingerprint drift!
- **Result**
  - Reviewed T14 committed as `0e1850a`. All 32 unit tests pass, including the half-integer boundary, post-cutoff mutations, outer validation label isolation, customer grouping, cache identity, and full-pipeline smoke checks. Removed 35 stale base matrix files.
  - The exact zone and cliff changes add one net base column (`p_med_in_z15` was added and `d_med_gt0` was replaced by `d_med_ge1`). The numeric/CatBoost stacks therefore have 357/363 base columns and 373/379 total columns. The six native `catalog_cats` features are customer-local strings. Both stacks exclude `cohort_norm`, `catalog_deep` and `catalog_deep_num`.
  - The pair table contains 201,222 customer-category rows and 35 inputs. Customer context consists of `ov_nord`, `ov_ncat`, `ov_rec`, `ov_pmed`, `cnt_share`, and `rec_diff`. Each of the six cached outer splits outputs 16 features from five customer-grouped inner models. Inner held-out labels are used for iteration selection. Pair features for the outer validation, test and March scoring sets use only labels from their corresponding outer training split.
  - All runs used `--seeds 42,1024,2026 --use-cache --infold-pair`, five cohort-stratified folds and Jan+Feb to March validation. The two rerankers reused 54 identical fold-local Stage 1 fits. The numeric base stack adversarial AUC was 0.6802513138666667 (five folds, seed 42, LightGBM leaves=31 trees=200 learning_rate=0.05, 75,000 train versus 25,000 test rows).

  | Run | Features | Mean monthly AP@20% | March temporal AP@20% | PR-AUC | Logloss | ROC-AUC | Top-20% ties OOF / test |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `lgb_pair_l31_ms3_v1` | 373 | 0.7797753935700524 | 0.773638300965403 | 0.7855586981056004 | 0.4339709215350455 | 0.8551991120755543 | 0.0 / 0.0 |
  | `lgb_pair_l63_ms3_v1` | 373 | 0.780381892057334 | 0.7724892267611992 | 0.785591956927607 | 0.43416068605747654 | 0.854984609822209 | 0.0 / 0.0 |
  | `stage2_top35_pair_ms3_v1` | 373 | 0.7807650342085156 | 0.7740264975276727 | 0.7848069657443383 | 0.4426559627660553 | 0.8534267691639593 | 0.0 / 0.0 |
  | `stage2_top45_pair_ms3_v1` | 373 | 0.780128550734232 | 0.7727631600766767 | 0.7852957563571623 | 0.43814559993222046 | 0.8540480124866031 | 0.0 / 0.0 |
  | `rank_lgb_pair_ms3_v1` | 373 | 0.7711881564185753 | 0.7624271561421035 | 0.7662809251365813 | 0.485352454391572 | 0.8330788241620369 | 0.0 / 0.0 |
  | `xgb_pair_ms3_v1` | 373 | 0.7801719537811532 | 0.7719032936189286 | 0.7855226369227093 | 0.4341844489639039 | 0.8549731440668091 | 0.00046666666666661527 / 0.0 |
  | `cat_pair_ms3_v1` | 379 | 0.7785605997803408 | 0.7726344636733742 | 0.7855497855422686 | 0.43397742623636965 | 0.8554451872325978 | 0.0 / 0.0 |

  All seven OOF and test arrays were finite with the expected dimensions. Recomputed metrics matched the logged precision.

  | Run | January OOF AP@20% | February OOF AP@20% | March OOF AP@20% | Pooled AP@20% | Pooled P@20% |
  |---|---:|---:|---:|---:|---:|
  | `lgb_pair_l31_ms3_v1` | 0.7923260540994969 | 0.7733089531938436 | 0.7736911734168168 | 0.7810240408830972 | 0.8336 |
  | `lgb_pair_l63_ms3_v1` | 0.7906413463267931 | 0.7735400709443702 | 0.7769642589008388 | 0.7818880945278518 | 0.8342666666666667 |
  | `stage2_top35_pair_ms3_v1` | 0.7920004106642766 | 0.7739151504780706 | 0.7763795414831997 | 0.7814595199452196 | 0.8332 |
  | `stage2_top45_pair_ms3_v1` | 0.792015364317282 | 0.7736711609338478 | 0.7746991269515664 | 0.7807092722808309 | 0.8322666666666667 |
  | `rank_lgb_pair_ms3_v1` | 0.7805444285192265 | 0.765273773709864 | 0.7677462670266352 | 0.7709952885117967 | 0.8262666666666667 |
  | `xgb_pair_ms3_v1` | 0.7902872624750715 | 0.7738722323535858 | 0.7763563665148022 | 0.7817803735892555 | 0.8344 |
  | `cat_pair_ms3_v1` | 0.7892480207356068 | 0.7716370645490097 | 0.7747967140564057 | 0.7791117046200998 | 0.8316666666666667 |

  These family comparisons include the requested model parameter changes and the new feature stack.

  | Run | T14 comparator | Δ mean monthly AP@20% | Δ March temporal AP@20% | Δ PR-AUC | Δ logloss |
  |---|---|---:|---:|---:|---:|
  | `lgb_pair_l31_ms3_v1` | `lgb_cc_l31_ms3_v1` | +0.018396672 | +0.015262911 | +0.007323261 | -0.004922518 |
  | `lgb_pair_l63_ms3_v1` | `lgb_cc_l63_ms3_v1` | +0.016880723 | +0.013981038 | +0.007135422 | -0.004701431 |
  | `stage2_top35_pair_ms3_v1` | `stage2_top35_cc_ms3_v1` | +0.018110146 | +0.016906592 | +0.007768445 | -0.008293441 |
  | `stage2_top45_pair_ms3_v1` | `stage2_top45_cc_ms3_v1` | +0.018188810 | +0.012636828 | +0.007530142 | -0.006758503 |
  | `rank_lgb_pair_ms3_v1` | `rank_lgb_cc_ms3_v1` | +0.013714497 | +0.013100680 | -0.002160306 | -0.008582153 |
  | `xgb_pair_ms3_v1` | `xgb_cc_ms3_v1` | +0.017483121 | +0.015851697 | +0.007090734 | -0.004797787 |
  | `cat_pair_ms3_v1` | `cat_cc_ms3_v1` | +0.018768004 | +0.018328508 | +0.008251899 | -0.005741483 |

  - Best single CV model was `stage2_top35_pair_ms3_v1` at 0.7807650342085156 (+0.017263865 versus the best T14 single). Best March holdout model was `stage2_top35_pair_ms3_v1` at 0.7740264975276727 (+0.013900165 versus T14).
  - The leading new features for `stage2_top35_pair_ms3_v1` by model importance were `pair_p_min` (34550.4), `pair_logit_min` (28587.8), `pair_rep_p_min` (7995.57), `pair_rec_p` (5673.38), `pair_p_mean` (3743.88).
  - The `cal_logit` blend used leave-one-month-out Platt calibration and optimized mean monthly AP@20% over 378 weight vectors on the labeled training OOF scores. Its weights were `lgb_pair_l31_ms3_v1` 40%, `lgb_pair_l63_ms3_v1` 19%, `stage2_top35_pair_ms3_v1` 15%, `stage2_top45_pair_ms3_v1` 9%, `rank_lgb_pair_ms3_v1` 4%, `xgb_pair_ms3_v1` 3%, `cat_pair_ms3_v1` 10%.
  - Blend OOF mean monthly AP@20% was 0.7818921601950831 (+0.017555501 versus T14 and +0.001127126 versus the best T15 single). Equal weights reached 0.7808231482796274. The reported blend CV uses the OOF predictions used to tune weights.
  - Blend OOF PR-AUC was 0.7858728947518918 (+0.007246920 versus T14), logloss was 0.4340555922608191 (-0.004778564), ROC-AUC was 0.8551651761641381, pooled AP@20% was 0.7823227972098198, pooled P@20% was 0.8345333333333333, and OOF ties were 0.0. Per-month OOF AP@20% was 2022-01-01 0.7934308682760253, 2022-02-01 0.7756460118367569, 2022-03-01 0.7765996004724675.
  - The blend reached the expected CV lower bound of 0.778, and the best individual temporal score reached the expected March lower bound of 0.772.
  - `submissions/sub_pair_v1.csv` passed `src.submission.validate_submission` after CSV readback. All 25,000 IDs matched the sample in order. Scores ranged from 0.029136007505158955 to 0.9880341705833923, with 0.0 top-20% ties.

### [T14] Breakthrough `cat_cycles` Feature Block (Per-Category Order & Unique-Date Cycles) + Multi-Family Tree Suite — `DONE`
- **Pre-step**: Inspect `git status` and commit the reviewed `T13` working tree first (`src/features/tempo_cycles.py`, `src/features/registry.py`, `tests/test_pipeline.py`, `experiments/log.csv`, `TASKS.md`, importance CSVs) before editing files for `T14`.
- **Forensic EDA Round-2 Breakthrough**:
  - Calibrated residual analysis on `lgb_tc_ms3_v1` (`0.73828` CV) revealed a massive second structural signal operating **exclusively at the `(customer_id, category)` level** (NOT `category2`, `brand`, or `gender_product`):
    - Every major `category` (`CLOTHES`, `FOOTWEAR`, `ACCESSORIES`, `PERFUME & BEAUTY`, `HOME`) exhibits the exact same 1-day vertical cliff at `c_dmed = (c_rec - 14) - c_gmed = 0 -> +1` (`FOOTWEAR`: `+29.7pp`, `ACCESSORIES`: `+24.2pp`; unique-date per-category cliff is even sharper at `+16.7pp` pooled vs `+13.4pp` order-level!) and the exact same `[90, 105)` dead zone cliff (`+15.5pp` rebound at `105+`).
    - On frequent multi-category VIPs (`n_ord >= 16`), `cat_cnt_in_zone` (number of repeated categories with `c_pmed in [-14, 105)`) creates a **`-17pp` to `-23.6pp` split**: e.g., `n_ord=16..25`: `zone0 = 0.759` vs `zone2+ = 0.524`; `n_ord=26..50`: `zone0 = 0.860` vs `zone2+ = 0.690`!
    - **Diagnostic verification on strict future March holdout (`Jan+Feb -> Mar`)**:
      - `T13` (`220` cols, 1-seed LGB `L31`): `mar_ap20 = 0.728065`, `PR-AUC = 0.759069`, `logloss = 0.449600`.
      - `T13 + cat_cycles` (`369` cols, 1-seed LGB `L31`): **`mar_ap20 = 0.756229` (`+0.02816`!)**, `PR-AUC = 0.771733`, `logloss = 0.443863`.
      - `T13 + cat_cycles` (`369` cols, 1-seed LGB `L63`): **`mar_ap20 = 0.756847` (`+0.02878`!!)**, `PR-AUC = 0.772507`, `logloss = 0.443488`.
      - March Rank `1..500` precision jumped `98.0% -> 99.2%` (`4` FPs), Rank `501..1000` jumped `90.8% -> 96.6%` (FPs cut by `63%`: `46 -> 17`), Rank `1001..2000` jumped `87.8% -> 91.0%`!
- **Deliverables**:
  1. Create `src/features/cat_cycles.py` implementing `CategoryCyclesFeatureBlock` (`name = "cat_cycles"`) and register it in `src/features/registry.py`. Strictly use cutoff-filtered `ctx.orders` (`<= scoring_date - 14d`), assemble cleanly via `pd.concat` (avoid DataFrame fragmentation warnings), output `float32` indexed by `customer_id`, zero forbidden columns, zero duplicate column names with existing blocks:
     - **A. Order-ID level per-category cycles (over all categories with `cnt >= 2`)**:
       - For each `(customer_id, category)` with `cnt >= 2`: compute `rec = min(days_before_scoring)`, `gmed = median(gaps)`, `gmean = mean(gaps)`, `g365 = median(gaps where prev days_before_cutoff <= 365)`, `pmed = gmed - rec`, `dmed = (rec - 14) - gmed`, `pmean = gmean - rec`, `p365 = g365 - rec`, `p2med = 2*gmed - rec`, `dist45 = |pmed - 45|`, `dist_core = |pmed - clip(pmed, 20, 70)|`, `in_core = (20 < pmed <= 70)`, `in_win = (0 < pmed <= 90)`, `in_dead = (90 <= pmed < 105)`, `in_lag = (-14 <= pmed <= 0)`, `in_zone = (-14 <= pmed < 105)`, `dgt0 = (dmed > 0)`.
       - **Customer-level aggregates across all repeated categories**: `cat_n_rep`, `cat_min_dist45`, `cat_max_dist45`, `cat_min_dist_core`, `cat_min_pmed`, `cat_max_pmed`, `cat_mean_pmed`, `cat_med_pmed`, `cat_wmean_pmed` (weighted by `cnt`), `cat_min_dmed`, `cat_max_dmed`, `cat_cnt_core`, `cat_frac_core`, `cat_cnt_win`, `cat_cnt_dead`, `cat_any_dead`, `cat_cnt_lag`, `cat_cnt_in_zone`, `cat_frac_in_zone`, `cat_any_in_zone`, `cat_cnt_dgt0`, `cat_frac_dgt0`, `cat_all_dgt0`.
       - **Key representative categories** (3 views: `closest` = min `dist45`, `dom` = max `cnt` tie-break min `rec`, `rec` = min `rec`): for each view include `pmed`, `dmed`, `gmed`, `rec`, `cnt`, `p365`, `p2med` (plus `pmean` for `dom`).
       - **Per-category pivots** for the 5 main categories (`CLOTHES` -> `cl`, `FOOTWEAR` -> `fw`, `ACCESSORIES` -> `ac`, `PERFUME & BEAUTY` -> `pb`, `HOME` -> `hm`): `cc_{short}_{pmed, dmed, gmed, rec, cnt, p365, p2med, pmean, in_zone, in_core, in_dead, in_lag, dgt0, dist45}`.
     - **B. Unique-date level per-category cycles** (collapsing same-day orders within `(customer_id, category)` -> sharper `+16.7pp` 1-day cliff):
       - Customer-level aggs: `catu_cnt_in_zone`, `catu_frac_in_zone`, `catu_cnt_dgt0`, `catu_frac_dgt0`, `catu_all_dgt0`, `catu_min_dist45`, `catu_min_pmed`, `catu_max_pmed`, `catu_min_dmed`, `catu_max_dmed`; `catu_rec_{pmed,dmed,gmed}`; `catu_dom_{pmed,dmed,gmed}`; and per-category pivots `ccu_{cl,fw,ac,pb}_{pmed,dmed,dgt0}`.
     - **C. Cross-category & overall-zone interactions**:
       - `last_is_dom_cat` (whether last order's category equals customer's dominant item category), `cat_active_90d`, `cat_active_180d`, `cat_active_365d`, plus `ov_plus_cat_in_zone` (`overall p_med in [-14, 105)` + `cat_cnt_in_zone`) and `ov_and_cat_zone0` (both `0`, using `ctx.baskets` overall `p_med` so `cat_cycles` stays self-contained!).
  2. Add unit tests in `tests/test_pipeline.py` verifying `cat_cycles` builds cleanly (including 1-order / 1-category customers), enforces the 14-day cutoff, produces identical unique-date vs order-id semantics on multi-order days, and has zero duplicate columns with all clean blocks (`F_NUM`, `F_CAT`). Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
  3. Run multi-seed (`--seeds 42,1024,2026`) tree-only experiments with `--use-cache` (NO `cohort_norm`!):
     - Feature set `F_NUM_CC = rfm,temporal,catalog,sessions_core,pricing_category,catalog_deep_num,tempo_cycles,cat_cycles`
     - Feature set `F_CAT_CC = rfm,temporal,catalog,sessions_core,pricing_category,catalog_deep,tempo_cycles,cat_cycles`
     - `lgb_cc_l31_ms3_v1`: `lightgbm` (`num_leaves=31`, `colsample_bytree=0.7`) on `F_NUM_CC`
     - `lgb_cc_l63_ms3_v1`: `lightgbm` (`--model-param num_leaves=63 --model-param min_child_samples=50 --model-param colsample_bytree=0.7`) on `F_NUM_CC`
     - `stage2_top35_cc_ms3_v1`: `lgb_top45` (`--model-param candidate_quantile=0.65`) on `F_NUM_CC`
     - `stage2_top45_cc_ms3_v1`: `lgb_top45` (`--model-param candidate_quantile=0.55`) on `F_NUM_CC`
     - `rank_lgb_cc_ms3_v1`: `lgb_rank` (`--model-param rank_query_size=500 --model-param eval_at=[100]`) on `F_NUM_CC`
     - `xgb_cc_ms3_v1`: `xgboost` on `F_NUM_CC`
     - `cat_cc_ms3_v1`: `catboost` on `F_CAT_CC`
  4. Blend the new `cc` multi-family tree suite (`scripts/blend.py --mode cal_logit` optimizing weights on CV) -> save validated submission `submissions/sub_catcyc_v1.csv` (verify `validate_submission` passes with `0.0` ties).
- **Acceptance**: Massive jump on BOTH `mean_monthly_ap20` (expected `~0.765–0.775+`) and `temporal_mar_ap20` (expected `~0.755–0.760+`) + `pr_auc` + `logloss` vs `T13` champion (`0.74068` CV / `0.73164` temp_mar).
- **Result**
  - Reviewed T13 committed as `caaff4e`. All 27 unit tests passed. The `cat_cycles` block adds 149 `float32` columns with stable names, including in sparse histories. Both clean stacks had unique feature names, cutoff-safe inputs and 75,000 train / 25,000 test rows.
  - The order view preserves distinct same-day baskets and their zero gaps. The date view collapses same-day baskets within a category. The category of a mixed basket is the category with the most items, with category names breaking ties. Active-category windows measure age in days from the cutoff.
  - Every model ran with seeds `42,1024,2026`, six CPU threads, five cohort-stratified OOF folds and the Jan+Feb → Mar holdout. Both stacks used cached features and omitted `cohort_norm`. LambdaRank used `query_size=500` and `eval_at=[100]`. The rerankers reused 54 identical fold-local Stage 1 fits and trained Stage 2 separately for each quantile.

  | Run | Features | Mean monthly AP@20% | March temporal AP@20% | PR-AUC | Logloss | ROC-AUC | Top-20% ties OOF / test |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `lgb_cc_l31_ms3_v1` | 369 | 0.7613787216170772 | 0.7583753896484546 | 0.7782354374618377 | 0.43889343971758826 | 0.8530485271478625 | 0.0 / 0.0 |
  | `lgb_cc_l63_ms3_v1` | 369 | 0.7635011692178075 | 0.7585081885879588 | 0.7784565349233973 | 0.43886211676556675 | 0.8530857836256805 | 0.0 / 0.0 |
  | `stage2_top35_cc_ms3_v1` | 369 | 0.7626548880386244 | 0.7571199052158815 | 0.7770385209858806 | 0.4509494039893505 | 0.8509554507869314 | 0.0 / 0.0 |
  | `stage2_top45_cc_ms3_v1` | 369 | 0.761939741216187 | 0.7601263322572468 | 0.7777656147543264 | 0.44490410304110906 | 0.851911748565803 | 0.0 / 0.0 |
  | `rank_lgb_cc_ms3_v1` | 369 | 0.7574736589523031 | 0.74932647588155 | 0.768441231562159 | 0.49393460746590717 | 0.8433191028496627 | 0.0 / 0.0 |
  | `xgb_cc_ms3_v1` | 369 | 0.7626888330788465 | 0.7560515969734155 | 0.7784319024651459 | 0.43898223552755505 | 0.8528701321435102 | 0.00019999999999997797 / 0.0 |
  | `cat_cc_ms3_v1` | 375 | 0.7597925956914939 | 0.7543059552465442 | 0.7772978867824989 | 0.43971890963873805 | 0.8526609261638743 | 0.0 / 0.0 |

  All seven OOF and test arrays were finite with the expected dimensions. Recomputed metrics matched the logged precision.

  | Run | January OOF AP@20% | February OOF AP@20% | March OOF AP@20% | Pooled AP@20% | Pooled P@20% |
  |---|---:|---:|---:|---:|---:|
  | `lgb_cc_l31_ms3_v1` | 0.7742549446628049 | 0.7522395594129856 | 0.757641660775441 | 0.7618508139275579 | 0.8219333333333333 |
  | `lgb_cc_l63_ms3_v1` | 0.7753315662197865 | 0.7551570988048965 | 0.7600148426287394 | 0.763981447169475 | 0.8240666666666666 |
  | `stage2_top35_cc_ms3_v1` | 0.7741732950076546 | 0.7526960251073821 | 0.7610953440008364 | 0.7630672575726776 | 0.8225333333333333 |
  | `stage2_top45_cc_ms3_v1` | 0.7741188815227893 | 0.7527858926417682 | 0.7589144494840039 | 0.7619785080558602 | 0.8216666666666667 |
  | `rank_lgb_cc_ms3_v1` | 0.7726064178903059 | 0.7483762740293888 | 0.751438284937215 | 0.7574829987059726 | 0.8175333333333333 |
  | `xgb_cc_ms3_v1` | 0.7749242399345201 | 0.7535168277610095 | 0.7596254315410097 | 0.7632653813237237 | 0.823 |
  | `cat_cc_ms3_v1` | 0.76956211005887 | 0.7530363554624675 | 0.7567793215531444 | 0.7604207539022612 | 0.8210666666666666 |

  The standalone LightGBM comparisons include the requested tree-configuration changes.

  | Run | T13 comparator | Δ mean monthly AP@20% | Δ March temporal AP@20% | Δ PR-AUC | Δ logloss |
  |---|---|---:|---:|---:|---:|
  | `lgb_cc_l31_ms3_v1` | `lgb_tc_ms3_v1` | +0.023097013 | +0.027161089 | +0.011299630 | -0.005748299 |
  | `lgb_cc_l63_ms3_v1` | `lgb_tc_ms3_v1` | +0.025219460 | +0.027293888 | +0.011520728 | -0.005779622 |
  | `stage2_top35_cc_ms3_v1` | `stage2_top35_tc_ms3_v1` | +0.022284687 | +0.025475589 | +0.011401630 | -0.007246766 |
  | `stage2_top45_cc_ms3_v1` | `stage2_top45_tc_ms3_v1` | +0.021881179 | +0.029748930 | +0.011300096 | -0.006522604 |
  | `rank_lgb_cc_ms3_v1` | `rank_lgb_tc_ms3_v1` | +0.021702756 | +0.021869608 | +0.010924572 | -0.006802680 |
  | `xgb_cc_ms3_v1` | `xgb_tc_ms3_v1` | +0.024196335 | +0.025407186 | +0.011836411 | -0.006073005 |
  | `cat_cc_ms3_v1` | `cat_tc_ms3_v1` | +0.021408621 | +0.026936134 | +0.010609423 | -0.005254740 |

  - Best single CV model was `lgb_cc_l63_ms3_v1` at 0.7635011692178075 (+0.023130968 versus the best T13 single). Best March holdout model was `stage2_top45_cc_ms3_v1` at 0.7601263322572468 (+0.028482016 versus T13).
  - The leading new features for `lgb_cc_l63_ms3_v1` by model importance were `cat_rec_cnt` (1507.18), `cat_closest_p2med` (1463.77), `cat_closest_gmed` (1271.54), `cat_closest_cnt` (1088.57), `cat_max_dist45` (1033.14).
  - The `cal_logit` blend used leave-one-month-out Platt calibration and optimized mean monthly AP@20% over 461 weight vectors on the labeled training OOF scores. Its weights were `lgb_cc_l31_ms3_v1` 3%, `lgb_cc_l63_ms3_v1` 61%, `stage2_top35_cc_ms3_v1` 3%, `stage2_top45_cc_ms3_v1` 5%, `rank_lgb_cc_ms3_v1` 11%, `xgb_cc_ms3_v1` 12%, `cat_cc_ms3_v1` 5%.
  - Blend OOF mean monthly AP@20% was 0.7643366593275643 (+0.023655651 versus T13 and +0.000835490 versus the best T14 single). Equal weights reached 0.7635901516766919. The reported blend CV uses the OOF predictions used to tune weights.
  - Blend OOF PR-AUC was 0.7786259748294494 (+0.012222996 versus T13), logloss was 0.43883415577232016 (-0.007250513), ROC-AUC was 0.8529323675177327, pooled AP@20% was 0.7641617777761339, pooled P@20% was 0.8238, and OOF ties were 0.0. Per-month OOF AP@20% was 2022-01-01 0.7762911554184626, 2022-02-01 0.754507465247195, 2022-03-01 0.7622113573170355.
  - The blend fell short of the expected CV lower bound of 0.765, and the best individual temporal score reached the expected March lower bound of 0.755.
  - `submissions/sub_catcyc_v1.csv` passed `src.submission.validate_submission` after CSV readback. All 25,000 IDs matched the sample in order. Scores ranged from 0.027122111844329548 to 0.9899065996809694, with 0.0 top-20% ties.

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
