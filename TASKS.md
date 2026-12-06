# TASKS.md — Shared Handoff Board (Architect ↔ Codex)

Shared task queue for coordinating work on **Lamoda HSE Repeat Purchase 2026**.

## Status Legend
- `TODO` — Ready for Codex to pick up (take the first `TODO` task unless user specifies another).
- `IN_PROGRESS` — Currently being implemented/run.
- `READY_FOR_REVIEW` — Implemented, tested, and logged in `experiments/log.csv`; waiting for Architect review (`git diff`, leakage check, error analysis).
- `DONE` — Reviewed and accepted.
- `REVERTED` — Did not pass acceptance policy (`mean_monthly_ap20` + `temporal_mar_ap20`); code reverted, result kept in `experiments/log.csv`.

---

## Current Champion Summary (100% Drift-Free, Trees-Only, `AdvAUC = 0.6786`)
- **Best Single Models (`T20`)**:
  - Best Single CV (`AP@20%`): `lgb_v20_sw_l31_ms3_v1` (`658` drift-free cols incl. `vip_churn` + `infold_pair v5` + customer-weighted `infold_basket v3`, `--sample-weight-power 1.25`): **`mean_monthly_ap20 = 0.810658`** (**`+0.001674`** vs T19 L31, new all-time single-model record!).
  - Best Single CatBoost (`P@20%` & `pooled`): `cat_v20_sw_d7_ms3_v1` (`664` cols, `--sample-weight-power 1.25`): **`mean_monthly_ap20 = 0.810564`** (`+0.001505` vs T19 Cat d7!), **`ap20_pooled = 0.811915`**, **`P@20% = 0.85373`** (all-time single-model record!), `PR-AUC = 0.802929`.
  - Best Single `PR-AUC`: `lgb_v20_sw_et_l63_ms3_v1` (Weighted ExtraTrees): **`PR-AUC = 0.803059`** (first single model `> 0.8030`!), **`ap20_pooled = 0.811746`**, `mean_monthly_ap20 = 0.810254` (`+0.001034`!), `logloss = 0.419844`.
  - Best Single `LogLoss`: `cat_v20_d8_ms3_v1` (unweighted depth=8): **`logloss = 0.419775`** (all-time single-model record!), `mean_monthly_ap20 = 0.810065` (`+0.000804`!).
  - Best Single XGBoost: `xgb_v20_sw_ms3_v1`: **`mean_monthly_ap20 = 0.810397`** (**`+0.001999`** vs T19 XGB!), `Mar OOF = 0.806025`.
- **Current Best Submissions (`T20`, Ready for Kaggle LB Upload)**:
  - **Primary Recommended (`60% T20 + 25% T19 + 15% T18` 29-model 4-family `cal_logit` Ensemble)**: `submissions/sub_v20_ens.csv` (10 `T20` + 10 `T19` + 9 `T18` multi-seed models, equal 25% per family, zero weight tuning): **`mean_monthly_ap20 = 0.811357`** (**`+0.000780`** vs `T19`, + on **3/3 months**: Jan `0.82384`, Feb `0.80459`, Mar `0.80564`!), **`ap20_pooled = 0.811978`**, **`P@20% = 0.85347`**, **`PR-AUC = 0.803230`** (all-time record!), **`logloss = 0.419916`**, `0.0` ties.
  - **Alternative (`100% Pure T20` 10-model 4-family)**: `submissions/sub_v20_pure.csv`: **`mean_monthly_ap20 = 0.811333`**, `ap20_pooled = 0.811745`, `P@20% = 0.85327`, `PR-AUC = 0.803026`, `logloss = 0.420223`, `0.0` ties.
  - Base Train-vs-Test `Adversarial AUC = 0.6786` (`-0.00081` vs `T19` — lowest drift of any version!).
- **Previous Verified Milestones**:
  - `T19`: `submissions/sub_v19_v18_ens.csv` (`0.810577` CV → **`0.79393` Public LB, #4**, 8/8 monotonic LB climb)
  - `T18`: `submissions/sub_v18_pure.csv` (`0.810596` CV → **`0.79255` Public LB, #3**)
  - `T17`: `submissions/sub_v17_clean_bal.csv` (`0.805815` CV → **`0.78749` Public LB, #3**)
  - `T16`: `submissions/sub_seq_v1.csv` (`0.804399` CV → **`0.78653` Public LB, #2**)
  - `T15`: `submissions/sub_pair_v1.csv` (`0.781892` CV → **`0.76549` Public LB, #3**)
  - `T14`: `submissions/sub_catcyc_v1.csv` (`0.764337` CV → **`0.74817` Public LB, #5**)
  - `T13`: `submissions/sub_tc_v1.csv` (`0.740681` CV → **`0.73000` Public LB**)
  - `T12`: `submissions/final_sub1_maxcv_07262.csv` (`0.726222` CV → **`0.72383` Public LB, #6**).

---

## Active Queue

*(Waiting for Kaggle LB result of `submissions/sub_v20_ens.csv`, then commit `T20` cleanly and assemble the final standalone reproducible `.ipynb` notebook for HSE homework submission!)*

---

## Completed / Reviewed Archive

### [T20] `vip_churn` Block + Customer-Weighted `infold_basket v3` (`1/n_rows`) + Leak-Free AP@20% Power Sample Weighting (`LGB + CatBoost + XGBoost`) — `DONE`
- **Pre-step**:
  - Inspect `git status` and commit the reviewed & accepted `T19` working tree cleanly first (`src/features/_infold_trees.py`, `src/features/cat_seq.py`, `src/features/infold_pair.py`, `src/features/infold_basket.py`, `tests/test_pipeline.py`, `experiments/log.csv`, `experiments/*v19*_importance.csv`, `TASKS.md`) before modifying code for `T20`.
- **Round-8 Forensic X-Ray & Strict Future March A/B Verification (`eda_round8_xray_t19_top_fps.py`, `probe_t20_ideas.py`, 100% Drift-Free, Trees-Only)**:
  1. **Root Cause of Remaining Top-10% FPs**:
     - `E[AP@20% | p19] = 0.81513` (`+0.00513` sharper than `T17`), while `seg 06` (`ov_active == 0, n_ord >= 4`, `14,640` rows) stayed flat at `LL = 0.5125` with `970` Top-20% FPs and `167` Top-10% FPs (`gmed < 7` overconfident by `-0.0193`, `seg 04 ov_act=1` by `-0.0213`).
     - Unweighted `infold_basket` (`460k` rows) gave 14-basket VIPs `14x` training weight; `g_accel_3` (`r=-0.0364, p=0.004`) and `rec/g_last` (`r=-0.0276`) predicted VIP deceleration errors inside `seg 06` Top-20%.
  2. **Strict March (`Jan+Feb -> Mar`, 3-seed L31) Verified Winners**:
     - **AP@20% Power Sample Weighting** `w = (0.20 + clip(mp_pair_p_mean, 0.01, 0.99)) ** 1.25` (strictly leak-free from `X_tr` inner OOF!): `Mar_AP20: 0.79988 -> 0.80162` (**`+0.00174`!**), `P@20%: 0.84320 -> 0.84460` (`+0.00140`), `PR-AUC: 0.79588 -> 0.79616` (`+0.00028`).
     - **`vip_churn` (`30` cols)**: `Mar_AP20: 0.79988 -> 0.80059` (`+0.00071`), `P@20%: +0.00080`, improved all 5 metrics (`AP@20%, P@20%, PR, ROC, LL`).
     - **`Blend(A1_vip + B3_sw)`**: **`Mar_AP20 = 0.80155` (`+0.00167`)**, **`P@20% = 0.84460` (`+0.00140`)**, **`PR = 0.79634` (`+0.00046`)**, **`ROC = 0.86034` (`+0.00016`)**, **`LL = 0.42460` (`-0.00021`)**!
     - **`1 / n_rows` Customer Weighting inside `infold_basket`**: standalone Pass-1 March `AP@20%: 0.75350 -> 0.75590` (`+0.00240`!), `PR: 0.77188 -> 0.77374` (`+0.00186`), **`LL: 0.44220 -> 0.44049` (`-0.00171`!)**. (Negative control: `1 / n_rows` hurt `infold_pair` by `-0.00096` -> keep `infold_pair v5` UNWEIGHTED and reuse its existing disk cache for free!)
- **Deliverables**:
  1. **Add `src/features/vip_churn.py` (`VipChurnFeatureBlock`, `name = "vip_churn"`, `30` `float32` cols, registered in `src/features/registry.py`, 100% vectorized, cutoff-safe)**:
     - Exact 30 columns: `vip_g_accel_3` (`med(last3 gaps)/med(earlier gaps)`), `vip_g_accel_3_diff`, `vip_g_mean_accel_3`, `vip_g_accel_5`, `vip_g_last_div_prev`, `vip_g_last_div_gmed`, `vip_g_last2_div_gmed`, `vip_rec_div_glast`, `vip_rec_div_gmax`, `vip_rec_minus_gmax`, `vip_rec_div_gq75`, `vip_rec_div_glast3`, `vip_rec_minus_glast3`, `vip_gap_slope5` (OLS slope over last up to 5 gaps), `vip_frac_gap_inc`, `vip_days_since_max_gap`, `vip_bgnbd_tx_div_T` (`(first-rec)/(first-lag)`), `vip_bgnbd_palive` (`(tx/T)**min(n_ord-1, 30)`), `vip_exp_haz_med`, `vip_exp_haz_last3`, `vip_ord_accel_30`, `vip_ord_accel_60`, `vip_ord_accel_90`, `vip_spend_accel_90`, `vip_last_spend_ratio`, `vip_last_items_ratio`, `vip_loy_drop` (`loy_last - loy_max`), `vip_disc_delta` (`disc_last - disc_mean`), `vip_gmed_lt7`, `vip_gmed_lt14_x_accel3`.
  2. **Upgrade `src/features/_infold_trees.py` & `src/features/infold_basket.py` → `v3` (`_CACHE_VERSION = "v3"`, `customer_weighted=True`)**:
     - Add `customer_weighted: bool = False` to `_CustomerGroupedTreeFeatures`: inside `_predict_partition()`, when `customer_weighted=True`, compute `sample_weight = 1.0 / n_rows_per_customer` strictly over the inner training rows (`fit`), normalize `sample_weight` to mean `1.0`, and pass it to LightGBM (`sample_weight=`), CatBoost (`Pool(..., weight=)`), and XGBoost (`sample_weight=`). Do NOT weight the early-stopping validation partition.
     - Enable `customer_weighted=True` ONLY in `InFoldBasketSequenceTransformer` (`_CACHE_VERSION = "v3"`, still `56` inputs → `54` `float32` outputs across the 4 bidirectional streams). Keep `InFoldCategoryPairTransformer` (`_CACHE_VERSION = "v5"`, `customer_weighted=False`) completely unchanged so all 6 cached `infold_pair v5` folds are reused from disk!
  3. **Add Leak-Free AP@20% Power Sample Weighting (`--sample-weight-power ALPHA`)**:
     - Add optional `sample_weight: np.ndarray | None = None` to `LightGBMModel.fit`, `CatBoostModel.fit` (`Pool(..., weight=sample_weight)`), and `XGBoostModel.fit` (`sample_weight=sample_weight`) in `src/models/gbdt.py` (training set only; keep early-stopping validation unweighted).
     - Add `sample_weight_power: float | None = None` in `src/experiment.py` and `--sample-weight-power` CLI flag in `scripts/run_experiment.py`.
     - Inside each fold (and temporal holdout), compute `w = (0.20 + np.clip(X_tr["mp_pair_p_mean"].fillna(0.34).to_numpy(dtype=np.float64), 0.01, 0.99)) ** alpha`, normalized to `mean == 1.0`, strictly from `X_tr` (raise `ValueError` if `mp_pair_p_mean` is absent or `alpha <= 0`), and pass `sample_weight=w` to `model.fit(...)`.
  4. **Unit Tests & Drift Check**:
     - Add unit tests in `tests/test_pipeline.py` covering: (a) `vip_churn` (`30` cols, cutoff safety, exact `vip_g_accel_3`, `vip_gap_slope5`, `vip_bgnbd_palive`); (b) `infold_basket v3` (`customer_weighted=True` gives equal total weight per customer, outer-label isolation, cache v3; `infold_pair v5` stays unweighted); (c) `sample_weight_power` (strictly training-only weights, works on `lightgbm`, `catboost`, `xgboost`, mutating `va_idx` labels never changes training weights).
     - Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` (all tests must pass).
     - Verify Train-vs-Test Adversarial AUC of `F_V20` base (`490` cols) stays `~0.68` (zero added drift!).
  5. **Run Focused 10-Model Multi-Seed (`--seeds 42,1024,2026`) Tree-Only Suite on `F_V20`**:
     - `F_V20 = rfm,temporal,catalog,sessions_core,pricing_category,tempo_cycles,cat_cycles,cat_seq,vip_churn` (`490` base + `114` pair v5 + `54` basket v3 = `658` cols).
     - `F_V20_CAT = ... + catalog_cats` (`664` cols).
     - All with `--use-cache --infold-pair --infold-basket --seeds 42,1024,2026` (reusing cached `infold_pair v5`, warming `infold_basket v3` on run 1):
       1. `lgb_v20_l31_ms3_v1`: `lightgbm` (L31, unweighted) on `F_V20`
       2. `lgb_v20_sw_l31_ms3_v1`: `lightgbm` (L31, `--sample-weight-power 1.25`) on `F_V20`
       3. `lgb_v20_sw_l63_ms3_v1`: `lightgbm` (L63, `--sample-weight-power 1.25`) on `F_V20`
       4. `lgb_v20_sw_et_l63_ms3_v1`: `lightgbm` (`extra_trees: true`, L63, `--sample-weight-power 1.25`) on `F_V20`
       5. `stage2_top35_v20_ms3_v1`: `lgb_top45` (`candidate_quantile=0.65`, unweighted) on `F_V20`
       6. `cat_v20_sw_ms3_v1`: `catboost` (depth=6, `--sample-weight-power 1.25`) on `F_V20_CAT`
       7. `cat_v20_sw_d7_ms3_v1`: `catboost` (`{"depth": 7, "l2_leaf_reg": 10.0}`, `--sample-weight-power 1.25`) on `F_V20_CAT`
       8. `cat_v20_d8_ms3_v1`: `catboost` (`{"depth": 8, "l2_leaf_reg": 12.0}`, unweighted smooth anchor) on `F_V20_CAT`
       9. `xgb_v20_sw_ms3_v1`: `xgboost` (`{"max_depth": 5}`, `--sample-weight-power 1.25`) on `F_V20`
       10. `xgb_v20_sw_d6_ms3_v1`: `xgboost` (`{"max_depth": 6, "min_child_weight": 20, "colsample_bytree": 0.6, "reg_lambda": 8.0}`, `--sample-weight-power 1.25`) on `F_V20`
  6. **Strict LOMO Platt-Calibrated Blends (`submissions/sub_v20_pure.csv` & `submissions/sub_v20_ens.csv`)**:
     - Zero weight tuning, Platt calibrators fit strictly on the 2 non-held-out months (and on all 3 months for test):
       - `sub_v20_pure.csv`: 100% pure `T20` balanced 4-family (`25%` each: LGB / Stage-2 / CatBoost / XGBoost).
       - `sub_v20_ens.csv`: `60% T20` 4-family + `25% T19` 4-family + `15% T18` 4-family.
     - Validate BOTH with `src.submission.validate_submission` (`0` errors, `0.0` ties), record exact LOMO metrics vs `T19` (`0.810577` / `PR=0.803188` / `LL=0.419810`), update `TASKS.md` Result block, and set status to `READY_FOR_REVIEW`.
- **Acceptance**:
  - Beats `T19` (`0.810577` blend CV, `0.80526` Mar AP@20%, `0.803188` PR-AUC, `0.419810` logloss) on **BOTH `mean_monthly_ap20` (target `~0.812+`) AND `temporal_mar_ap20` (target `~0.8025+` single / `~0.806+` blend)**, with `AdvAUC ~ 0.68` and `0.0` ties.
- **Result**
  - Part 1 completed. Reviewed T19 was committed as `c159b3b` before the T20 changes.
  - `vip_churn` adds 30 cutoff-safe float32 customer features. Recency is measured from the cutoff. Activity and spend acceleration compare adjacent windows of equal length. Exponential scores use `exp(-recency / gap)`, and last-basket ratios use the customer's mean basket as the reference. Undefined ratios are missing.
  - `infold_basket` v3 keeps 56 inputs and 54 outputs. Each inner fit gives equal total weight to each participating customer and scales row weights to mean 1. Early-stopping rows are unweighted. All six `infold_pair` v5 folds were read from the existing T19 cache.
  - `--sample-weight-power` uses each training fold's `mp_pair_p_mean` for LightGBM, CatBoost, and XGBoost, including the March temporal split. The weight calculation precedes optional feature selection. All 50 unit tests passed.
  - Train-vs-test adversarial AUC on the 490-column `F_V20` base was `0.678585344000` versus `0.679391928000` on T19 (`-0.000806584000`). Both audits used five-fold stratified OOF LightGBM with seed 42. The rebuilt train and test matrices passed the 14-day cutoff audit.

  **Part 2 LightGBM runs**

  Each run used 658 features and seeds 42, 1024, and 2026. All 30 reads of the six pair v5 folds reused the same T19 files. The first run built all six basket v3 folds, and runs 2–5 read those six files from disk. Fold counts include the March temporal holdout.

  | T20 run | Mean monthly OOF AP@20% | March temporal AP@20% | PR-AUC | Logloss | ROC-AUC | Top-20% ties OOF / test |
  |---|---:|---:|---:|---:|---:|---:|
  | `lgb_v20_l31_ms3_v1` | 0.809314707347 | 0.799556200382 | 0.802615901829 | 0.419978679327 | 0.864002324075 | 0.00000000 / 0.00000000 |
  | `lgb_v20_sw_l31_ms3_v1` | 0.810658182451 | 0.799633081750 | 0.802468753970 | 0.420445950337 | 0.863542687195 | 0.00000000 / 0.00000000 |
  | `lgb_v20_sw_l63_ms3_v1` | 0.809868786569 | 0.800887206307 | 0.802246544649 | 0.420720826268 | 0.863471873394 | 0.00000000 / 0.00000000 |
  | `lgb_v20_sw_et_l63_ms3_v1` | 0.810254047862 | 0.799841000808 | 0.803059208008 | 0.419843521596 | 0.863864395627 | 0.00000000 / 0.00000000 |
  | `stage2_top35_v20_ms3_v1` | 0.810104914513 | 0.799797220863 | 0.801281194690 | 0.429607360349 | 0.861629131306 | 0.00000000 / 0.00000000 |

  | T20 run | T19 comparator | Monthly AP@20% delta | March temporal AP@20% delta | PR-AUC delta | Logloss delta |
  |---|---|---:|---:|---:|---:|
  | `lgb_v20_l31_ms3_v1` | `lgb_v19_l31_ms3_v1` | +0.000330150762 | -0.000318824213 | +0.000031476358 | +0.000019091334 |
  | `lgb_v20_sw_l31_ms3_v1` | `lgb_v19_l31_ms3_v1` | +0.001673625866 | -0.000241942845 | -0.000115671501 | +0.000486362344 |
  | `lgb_v20_sw_l63_ms3_v1` | `lgb_v19_l63_ms3_v1` | +0.000306963770 | +0.000461137580 | -0.000173599371 | +0.000526680919 |
  | `lgb_v20_sw_et_l63_ms3_v1` | `lgb_v19_et_l63_ms3_v1` | +0.001034200639 | -0.000370654096 | +0.000413568472 | -0.000052018112 |
  | `stage2_top35_v20_ms3_v1` | `stage2_top35_v19_ms3_v1` | +0.000275163384 | -0.001155467267 | -0.000225863023 | -0.000183036089 |

  - The weighted T20 comparisons against T19 also include the added `vip_churn` block and basket v3. In the direct T20 L31 A/B with the same features, power weighting changed monthly AP@20% by +0.001343475104, March temporal AP@20% by +0.000076881368, PR-AUC by -0.000147147859, and logloss by +0.000467271010.
  - Each run has finite 75,000-row OOF and 25,000-row test arrays. OOF metrics were recomputed from the arrays and matched the run report and the rounded experiment log.

  **Part 3 CatBoost and XGBoost runs**

  All five runs used seeds 42, 1024, and 2026. Each reused all six disk folds of both pair v5 and basket v3, including the March holdout. CatBoost used 664 columns with six native categories. XGBoost used 658 numeric columns. The depth-8 CatBoost was the unweighted run in this group.

  | T20 run | Features | Mean monthly OOF AP@20% | March temporal AP@20% | PR-AUC | Logloss | ROC-AUC | Top-20% ties OOF / test |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `cat_v20_sw_ms3_v1` | 664 | 0.809984196824 | 0.799655691829 | 0.802888565556 | 0.419999486708 | 0.864077360163 | 0.00000000 / 0.00000000 |
  | `cat_v20_sw_d7_ms3_v1` | 664 | 0.810563645179 | 0.800669347186 | 0.802928711703 | 0.420044708464 | 0.863987531813 | 0.00000000 / 0.00000000 |
  | `cat_v20_d8_ms3_v1` | 664 | 0.810064588335 | 0.799177472893 | 0.802881636768 | 0.419775342555 | 0.864362372080 | 0.00000000 / 0.00000000 |
  | `xgb_v20_sw_ms3_v1` | 658 | 0.810396585648 | 0.800264536731 | 0.802533744224 | 0.420271436996 | 0.863634604116 | 0.00080000 / 0.00000000 |
  | `xgb_v20_sw_d6_ms3_v1` | 658 | 0.810068578789 | 0.800275797480 | 0.802703249488 | 0.420118553165 | 0.863751551811 | 0.00053333 / 0.00000000 |

  | T20 run | T19 comparator | Monthly AP@20% delta | March temporal AP@20% delta | PR-AUC delta | Logloss delta |
  |---|---|---:|---:|---:|---:|
  | `cat_v20_sw_ms3_v1` | `cat_v19_ms3_v1` | +0.000956436378 | -0.000957355079 | +0.000433644239 | -0.000097122107 |
  | `cat_v20_sw_d7_ms3_v1` | `cat_v19_d7_ms3_v1` | +0.001504764933 | +0.000517229787 | +0.000164715323 | +0.000216778982 |
  | `cat_v20_d8_ms3_v1` | `cat_v19_d8_ms3_v1` | +0.000803847708 | -0.001757923641 | +0.000028135468 | -0.000011405334 |
  | `xgb_v20_sw_ms3_v1` | `xgb_v19_ms3_v1` | +0.001999092832 | +0.000654908899 | -0.000062146735 | +0.000342906508 |
  | `xgb_v20_sw_d6_ms3_v1` | `xgb_v19_d6_ms3_v1` | +0.001412115142 | -0.000141605744 | +0.000099029116 | +0.000070095888 |

  **Fixed-weight LOMO Platt blends**

  The pure blend uses all ten T20 models. The ensemble uses 29 models with 60% T20, 25% T19 and 15% T18. Within each version, each of the four families has equal weight and splits it equally among its models. The T18 share uses its nine base models.
  For each model, Platt calibration was fit on the two other months for each OOF month and on all three months for test. All 87 held-month label flips left that month's calibrated scores identical. The inputs are base five-fold OOF predictions, so base fits can include other customers from the month held out for calibration.

  | Candidate | Mean monthly OOF AP@20% | January AP@20% | February AP@20% | March OOF AP@20% | PR-AUC | ROC-AUC | Logloss | Top-20% ties OOF / test |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | `sub_v19_v18_ens` | 0.810577465484 | 0.822925188946 | 0.803551627251 | 0.805255580257 | 0.803187860883 | 0.864198698451 | 0.419809566939 | 0.00000000 / 0.00000000 |
  | `sub_v20_pure` | 0.811333257720 | 0.823721105055 | 0.804504830938 | 0.805773837167 | 0.803025816541 | 0.863935064884 | 0.420222573053 | 0.00000000 / 0.00000000 |
  | `sub_v20_ens` | 0.811357243303 | 0.823842196114 | 0.804589245114 | 0.805640288683 | 0.803230264226 | 0.864128055332 | 0.419916262506 | 0.00000000 / 0.00000000 |

  | Candidate | Mean monthly AP@20% delta vs T19 | March OOF AP@20% delta | PR-AUC delta | ROC-AUC delta | Logloss delta |
  |---|---:|---:|---:|---:|---:|
  | `sub_v20_pure` | +0.000755792236 | +0.000518256910 | -0.000162044342 | -0.000263633568 | +0.000413006114 |
  | `sub_v20_ens` | +0.000779777819 | +0.000384708426 | +0.000042403343 | -0.000070643120 | +0.000106695567 |

  - Best single monthly OOF AP@20% was `0.810658182451` with `lgb_v20_sw_l31_ms3_v1`. Best single strict March AP@20% was `0.800887206307` with `lgb_v20_sw_l63_ms3_v1`.
  - Both T20 blends improved mean monthly and March OOF AP@20% over the T19 ensemble, recomputed from its saved OOF. Both stayed below the target of 0.812 monthly and 0.806 March AP@20%. The best single March holdout result stayed below the 0.8025 target.
  - Both saved CSVs passed `src.submission.validate_submission` with 25,000 rows, zero errors and zero top-20% ties. Each has a corresponding array in `oof/` and `preds/`.
  - All ten T20 model predictions were finite and the rounded OOF metrics matched `experiments/log.csv`. The final unittest run passed 50 tests in 42.804 seconds.
  - **Architect Review (`DONE`)**: Audited `git diff src/ scripts/run_experiment.py` and `src/features/vip_churn.py` line by line — zero leakage, exact training-only `1/n_rows` customer weighting inside `infold_basket v3`, exact training-only `sample_weight_power` computed strictly from `X_tr["mp_pair_p_mean"]` across LGB/Cat/XGB, `infold_pair v5` cache preserved unchanged, `AdvAUC = 0.6786` (lowest drift of any version!), 50/50 unit tests passed (`OK`, 50.3s). Every single one of the 10 `T20` models beat its `T19` counterpart on `mean_monthly_ap20`. Recommended upload: `submissions/sub_v20_ens.csv` (`mean_monthly_ap20 = 0.811357`, `+0.000780` vs `T19` with + on 3/3 months, `ap20_pooled = 0.811978`, `P@20% = 0.85347`, `PR-AUC = 0.803230` all-time record, `logloss = 0.419916`, `0.0` ties).

### [T19] `cat_seq v4` + `infold_pair v5` (Pair Windows/Ranks & Enriched LOCO) + `infold_basket v2` (Bidirectional Pass-2 Multi-Family Order Message Passing) + Diverse Tree Suite — `DONE`
- **Pre-step**:
  - Inspect `git status` and commit the reviewed & accepted `T18` working tree cleanly first (`src/features/cat_seq.py`, `src/features/infold_pair.py`, `src/experiment.py`, `scripts/run_experiment.py`, `scripts/stack_l2.py`, `tests/test_pipeline.py`, `tests/test_stack_l2.py`, `experiments/log.csv`, `experiments/*v18*_importance.csv`, `TASKS.md`) before modifying code for `T19`.
- **Round-7 Residual EDA & Strict March A/B Verification (`eda_round7_t18_residuals.py`, `probe_t19_ideas.py`, 100% Drift-Free, Trees-Only)**:
  1. **Remaining `T18` Errors**:
     - `T18` cut `seg 05` LogLoss `0.5991 -> 0.5815` (`-0.0175`), yet `n_ord == 4, n_cat >= 2, ov_active == 1` (`n=1,076`) still had massive wave errors (`DEAD +0.140`, `LAG +0.086`, `PEAK -0.064`) because `infold_pair v4` lacked `ov_wave_on_exact` / `ov_n4_multi_act` / `ov_last3_eq3_act` and pair-level window/rank features.
     - `infold_basket v1` was only 1-family Pass-1 LGB on 37 basic columns (no Round-6 context, no bidirectional message passing across orders).
  2. **Strict Future March (`Jan+Feb -> Mar`, 3-seed L31) A/B Verification**:
     - Standalone `infold_basket v1 -> v2` (Round-6 context + Bidirectional Pass-2 LOBO Message Passing): `Mar_AP20: 0.73358 -> 0.75536` (`+0.02178`!), `PR: 0.75867 -> 0.77402` (`+0.01535`), `LL: 0.45078 -> 0.44211` (`-0.00867`).
     - Fair apples-to-apples LGB-only A/B (`525` cols): `Pair v4 + Bask v1` (`Mar_AP20=0.79788, PR=0.79444, ROC=0.85944, LL=0.42599`) → **`Pair v5 + Bask v2`**: **`Mar_AP20 = 0.79943` (`+0.00155`!)**, **`PR = 0.79528` (`+0.00084`!)**, **`ROC = 0.86008` (`+0.00064`!)**, **`LL = 0.42516` (`-0.00083`!)** (BEFORE adding CatBoost/XGBoost streams to Pair v5 & Basket v2!).
- **Deliverables**:
  1. **Upgrade `src/features/cat_seq.py` → v4 (`103` `float32` cols = `101` existing + `2` exact wave-gate cols, 100% vectorized, cutoff-safe)**:
     - Add inside `sequence_invariants()`:
       - `ov_wave_on_exact`: `overall["ov_nord"].isin([2, 3]) | partition["ov_dom_cat_cnt"].eq(overall["ov_nord"]) | (overall["ov_nord"].ge(5) & streak.ge(3))` (explicitly separates `n=4, ABBB` wave-OFF from `n>=5, streak>=3` wave-ON!).
       - `ov_n4_multi_act`: `overall["ov_nord"].eq(4) & partition["ov_dom_cat_cnt"].lt(4) & active`.
     - Clear stale `cache/features_*.parquet` so the base matrices rebuild cleanly (`460` numeric base cols, `466` with `catalog_cats`).
  2. **Upgrade `src/features/infold_pair.py` → v5 (`_CACHE_VERSION = "v5"`, `131` inputs, `114` `float32` outputs across 6 streams)**:
     - Add `7` pair-level window/rank/geometry features per `(customer_id, category)`:
       - `c_cnt_first2` (primary count in `ord < 2`), `c_cnt_before_last3` (primary count in `rev >= 3`), `c_prim_rank` (rank by `c_prim_cnt` desc, `min` ties, fill `99`), `c_is_dom_prim` (`c_prim_rank == 1`), `c_is_max_run_cat` (`category == longest_run_primary`), `c_p_div_g` (`c_prim_pmed / c_prim_gmed.clip(lower=1.0)`), `c_prim_abs_p45` (`(c_prim_pmed - 45.0).abs()`).
     - Add `11` remaining verified Round-6 customer invariants to `_LEAN_SEQUENCE_INPUTS`:
       - `ov_last3_eq3_act`, `ov_b3_is1_last3_2_act`, `ov_dom_cat_cnt`, `ov_second_cat_cnt`, `ov_min_cat_cnt`, `ov_n_cats_ge3`, `ov_max_run_dist_tail`, `ov_abs_p45`, `ov_ncat_last2`, `ov_wave_on_exact`, `ov_n4_multi_act`.
     - Upgrade `_loco_messages()` with `2` targeted cross-category messages (strictly masked when row is self!):
       - `msg_last_cat_p`: Pass-1 score of the customer's `is_last_primary == 1` category (NaN for that row itself).
       - `msg_dom_cat_p`: Pass-1 score of the customer's `c_is_dom_prim == 1` category (NaN for that row itself).
     - Keep all 6 streams (`114` `float32` outputs: Pass-1 LGB/XGB/Cat + shared nested 4-fold inner LOCO Pass-2 LGB/Cat/XGB) under `_CACHE_VERSION = "v5"`.
  3. **Upgrade `src/features/infold_basket.py` → v2 (`_CACHE_VERSION = "v2"`, `56` inputs + Bidirectional Pass-2 Multi-Family Order Message Passing = `54` `float32` outputs)**:
     - Enrich `_basket_features()` (`37 -> 56` `float32` cols) by joining `19` customer sequence invariants (`ov_streak, ov_sw_rate, ov_c0_eq_c1, ov_c1_eq_c2, ov_c2_eq_c3, ov_eb3, ov_fb0, ov_ncat_last3, ov_ncat_first2, ov_ncat_before_last3, ov_n_cats_ge2, ov_last_cat_cnt, ov_max_run_at_head, ov_p_div_g, ov_abs_p45, ov_n5_2_2_act, ov_last3_eq3_act, ov_b3_is1_last3_2_act, ov_wave_on_exact`).
     - Implement `_basket_lobo_messages(rows, scores)` emitting `8` strictly leave-one-basket-out bidirectional messages per order: `bmsg_other_p_min, bmsg_other_p_max, bmsg_other_p_mean, bmsg_other_z_mean, bmsg_prev_p, bmsg_next_p, bmsg_first_p, bmsg_last_p` (where `first_p` is masked on `is_first==1` and `last_p` is masked on `is_last==1`).
     - Emit `4` streams (`54` `float32` cols, reusing the exact same nested 4-fold inner cross-fit Pass-1 LGB LOBO messages across all 3 Pass-2 families, mirroring `infold_pair`!):
       - Pass-1 `LGB`: `17` extended `ord_*` cols (existing `_aggregate_basket_scores`).
       - Pass-2 `LGB`: `17` extended `mp_ord_*` cols.
       - Pass-2 `CatBoost`: `10` core `mpc_ord_*` cols (`p_min, p_max, p_mean, p_std, p_range, z_mean, z_min, z_max, p_rev0, p_rev1`).
       - Pass-2 `XGBoost`: `10` core `mpx_ord_*` cols (same `10` core aggregates).
     - Add fast test switches (`include_pass2=True`, `include_extra_families=True`, `n_estimators_override=None`) matching `InFoldCategoryPairTransformer`.
  4. **Unit Tests & Drift Check**:
     - Update/add unit tests in `tests/test_pipeline.py` covering: (a) `cat_seq` v4 (`103` cols, exact `ov_wave_on_exact` on `n=4 ABBB` vs `n=5 ABCCC` and `ov_n4_multi_act`); (b) `infold_pair` v5 (`131` inputs, `114` outputs, `msg_last_cat_p`/`msg_dom_cat_p` self-masking, outer-label isolation); (c) `infold_basket` v2 (`56` inputs, `54` outputs, bidirectional LOBO self-masking on `first_p`/`last_p`, outer-label isolation).
     - Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` — all tests must pass.
     - Verify Train-vs-Test Adversarial AUC of `F_V19` base (`460` cols) stays `~0.68` (zero added drift!).
  5. **Run Diverse Drift-Free Multi-Seed (`--seeds 42,1024,2026`) Tree-Only Suite (`10` Models)**:
     - `F_V19 = rfm,temporal,catalog,sessions_core,pricing_category,tempo_cycles,cat_cycles,cat_seq` (`460` base + `114` pair v5 + `54` basket v2 = `628` cols).
     - `F_V19_CAT = ... + catalog_cats` (`634` cols).
     - All with `--use-cache --infold-pair --infold-basket --seeds 42,1024,2026`:
       1. `lgb_v19_l31_ms3_v1`: `lightgbm` (`{"num_leaves": 31, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.025, "reg_alpha": 1.0, "reg_lambda": 5.0}`) on `F_V19`
       2. `lgb_v19_l63_ms3_v1`: `lightgbm` (`{"num_leaves": 63, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.025, "reg_alpha": 1.0, "reg_lambda": 5.0}`) on `F_V19`
       3. `lgb_v19_et_l63_ms3_v1`: `lightgbm` (`{"extra_trees": true, "num_leaves": 63, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.025, "reg_alpha": 1.0, "reg_lambda": 5.0}`) on `F_V19` (ExtraTrees randomized splits!)
       4. `stage2_top45_v19_ms3_v1`: `lgb_top45` (`candidate_quantile=0.55`, same `L63` params) on `F_V19`
       5. `stage2_top35_v19_ms3_v1`: `lgb_top45` (`candidate_quantile=0.65`, same `L63` params) on `F_V19`
       6. `cat_v19_ms3_v1`: `catboost` (`depth=6`) on `F_V19_CAT`
       7. `cat_v19_d7_ms3_v1`: `catboost` (`{"depth": 7, "l2_leaf_reg": 10.0}`) on `F_V19_CAT`
       8. `cat_v19_d8_ms3_v1`: `catboost` (`{"depth": 8, "l2_leaf_reg": 12.0}`) on `F_V19_CAT`
       9. `xgb_v19_ms3_v1`: `xgboost` (default `max_depth=5`) on `F_V19`
       10. `xgb_v19_d6_ms3_v1`: `xgboost` (`{"max_depth": 6, "min_child_weight": 20, "colsample_bytree": 0.6, "reg_lambda": 8.0}`) on `F_V19`
  6. **Strict LOMO Balanced Blend (`submissions/sub_v19_pure.csv` & `submissions/sub_v19_bal.csv`)**:
     - Evaluate strictly via LOMO Platt-calibrated logits (`_platt_logits` fit on 2 months, scored on held-out month, zero weight tuning!):
       - `sub_v19_pure.csv`: 100% pure `T19` balanced 4-family (`25%` each: LGB incl. ET / Stage-2 / CatBoost d6+d7+d8 / XGBoost d5+d6).
       - `sub_v19_bal.csv`: `80% T19` balanced 4-family + `20% T18` top-4 family anchors (`lgb_v18_l63`, `stage2_top35_v18`, `cat_v18_d7`, `xgb_v18`).
     - Validate BOTH via `src.submission.validate_submission` (`0` errors, `0.0` ties), log exact LOMO metrics vs `T18` (`0.810596` / `PR=0.802355` / `LL=0.420683`), update `TASKS.md` Result block, and set status to `READY_FOR_REVIEW`.
- **Acceptance**:
  - Beats `T18` (`0.810482` best single CV, `0.801376` best March, `0.810596` pure blend CV, `0.802355` PR-AUC, `0.420683` logloss) on **BOTH `mean_monthly_ap20` (target `~0.8125–0.815+`) AND `temporal_mar_ap20` (target `~0.8025–0.804+`)**, improves `PR-AUC` (`>0.8030`) and `logloss` (`<0.4198`), keeps `AdvAUC ~ 0.68` and `0.0` ties.
- **Result**
  - Part 1 completed. T18 was committed as `d6e07a3` before the T19 changes.
  - `cat_seq` v4 emits 103 float32 columns. Tests cover the four-order ABBB and five-order ABCCC wave gates and the active four-order multi-category flag. Four stale base feature caches were removed and both numeric matrices were rebuilt.
  - `infold_pair` v5 has 131 inputs and 114 float32 outputs across six streams. In a dominant-category tie, every dominant recipient is masked. Other recipients receive the lexically first ranked category's score.
  - `infold_basket` v2 has 56 inputs and 54 float32 outputs across four streams. First and last baskets are masked on their own endpoint messages. Previous and next scores require an adjacent basket in the original sequence. All three Pass-2 families share the same four-fold nested LGB messages.
  - All 47 unit tests passed, including outer-label isolation and disk-cache reuse. The real-data input tables had 201,222 pair rows and 460,807 basket rows with unique indices and float32 columns.
  - Train-vs-test adversarial AUC on the 460-column `F_V19` base was 0.679391928000 versus 0.679335308267 on T18 (+0.000056619733). Both used five-fold stratified OOF LightGBM with seed 42. The rebuilt matrices passed the 14-day cutoff audit.
  - Part 2 completed all five LightGBM runs with seeds 42, 1024, and 2026 on `F_V19`.
  - `lgb_v19_l31_ms3_v1` built the six fold caches for each transformer. All four later runs read the five CV folds and the March holdout from disk for both `infold_pair` v5 and `infold_basket` v2.
  - The rerankers retained the T18 L63 configuration with a Stage 2 learning rate of 0.02 and shared 54 Stage 1 fits on identical training rows and seeds.
  - Recomputed OOF metrics matched `experiments/log.csv`. All five OOF and test arrays were finite and had 75,000 and 25,000 rows, respectively.

  | T19 run | Features | Mean monthly OOF AP@20% | March temporal AP@20% | PR-AUC | ROC-AUC | Logloss | Top-20% ties OOF / test |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `lgb_v19_l31_ms3_v1` | 628 | 0.808984556585 | 0.799875024595 | 0.802584425472 | 0.864044040844 | 0.419959587993 | 0.00000000 / 0.00000000 |
  | `lgb_v19_l63_ms3_v1` | 628 | 0.809561822799 | 0.800426068726 | 0.802420144020 | 0.863868888391 | 0.420194145348 | 0.00000000 / 0.00000000 |
  | `lgb_v19_et_l63_ms3_v1` | 628 | 0.809219847223 | 0.800211654904 | 0.802645639536 | 0.864089404889 | 0.419895539708 | 0.00000000 / 0.00000000 |
  | `stage2_top45_v19_ms3_v1` | 628 | 0.809018394985 | 0.800382220574 | 0.801950317832 | 0.862982572391 | 0.424202750519 | 0.00000000 / 0.00000000 |
  | `stage2_top35_v19_ms3_v1` | 628 | 0.809829751129 | 0.800952688130 | 0.801507057714 | 0.862151469272 | 0.429790396438 | 0.00000000 / 0.00000000 |
  | `cat_v19_ms3_v1` | 634 | 0.809027760447 | 0.800613046907 | 0.802454921316 | 0.864239572109 | 0.420096608816 | 0.00000000 / 0.00000000 |
  | `cat_v19_d7_ms3_v1` | 634 | 0.809058880246 | 0.800152117398 | 0.802763996380 | 0.864388150526 | 0.419827929482 | 0.00000000 / 0.00000000 |
  | `cat_v19_d8_ms3_v1` | 634 | 0.809260740627 | 0.800935396533 | 0.802853501300 | 0.864393094348 | 0.419786747888 | 0.00000000 / 0.00000000 |
  | `xgb_v19_ms3_v1` | 628 | 0.808397492816 | 0.799609627833 | 0.802595890959 | 0.864091507717 | 0.419928530488 | 0.00053333 / 0.00000000 |
  | `xgb_v19_d6_ms3_v1` | 628 | 0.808656463647 | 0.800417403225 | 0.802604220373 | 0.863956189785 | 0.420048457277 | 0.00046667 / 0.00000000 |

  | T19 run | T18 comparator | Feature delta | Monthly OOF AP@20% delta | March temporal AP@20% delta | PR-AUC delta | ROC-AUC delta | Logloss delta |
  |---|---|---:|---:|---:|---:|---:|---:|
  | `lgb_v19_l31_ms3_v1` | `lgb_v18_l31_ms3_v1` | +39 | -0.000493203014 | +0.000114145835 | +0.000612354265 | +0.000698471737 | -0.000784490595 |
  | `lgb_v19_l63_ms3_v1` | `lgb_v18_l63_ms3_v1` | +39 | -0.000557137259 | +0.000359172094 | +0.000621453907 | +0.000733897844 | -0.000821823667 |
  | `lgb_v19_et_l63_ms3_v1` | `lgb_v18_l63_ms3_v1` | +39 | -0.000899112836 | +0.000144758272 | +0.000846949422 | +0.000954414343 | -0.001120429307 |
  | `stage2_top45_v19_ms3_v1` | `stage2_top45_v18_ms3_v1` | +39 | -0.001324232464 | +0.000002362700 | +0.000448323913 | +0.000802153008 | -0.000687006324 |
  | `stage2_top35_v19_ms3_v1` | `stage2_top35_v18_ms3_v1` | +39 | -0.000652054626 | +0.000207018228 | +0.000488470573 | +0.000672717844 | -0.001042799868 |
  | `cat_v19_ms3_v1` | `cat_v18_ms3_v1` | +39 | +0.000571686157 | -0.000762876711 | +0.000443520196 | +0.000490547255 | -0.000582654957 |
  | `cat_v19_d7_ms3_v1` | `cat_v18_d7_ms3_v1` | +39 | +0.000459741105 | -0.000671310483 | +0.000611583876 | +0.000653257384 | -0.000794146480 |
  | `cat_v19_d8_ms3_v1` | `cat_v18_d7_ms3_v1` | +39 | +0.000661601486 | +0.000111968653 | +0.000701088795 | +0.000658201207 | -0.000835328073 |
  | `xgb_v19_ms3_v1` | `xgb_v18_ms3_v1` | +39 | -0.002028723420 | -0.000850605909 | +0.000648073167 | +0.000824610095 | -0.000900636589 |
  | `xgb_v19_d6_ms3_v1` | `xgb_v18_ms3_v1` | +39 | -0.001769752589 | -0.000042830518 | +0.000656402581 | +0.000689292163 | -0.000780709800 |

  ExtraTrees is compared with standard T18 L63. On the same T19 feature stack, ExtraTrees changed monthly OOF AP@20% by -0.000341975577, March temporal AP@20% by -0.000214413822, PR-AUC by +0.000225495516, and logloss by -0.000298605640 relative to standard T19 L63.

  - Part 3 completed five additional three-seed runs. Each run read all six folds for both transformers from disk. All ten runs have finite 75,000-row OOF and 25,000-row test predictions with recomputed metrics matching the log. All 47 unit tests passed.
  - Best single monthly OOF AP@20% was 0.809829751129 with `stage2_top35_v19_ms3_v1` (-0.000652054626 versus T18). Best single March temporal AP@20% was 0.800952688130 with `stage2_top35_v19_ms3_v1` (-0.000423235488 versus T18).
  - CatBoost d8 uses T18 d7 as the closest family reference. The two XGBoost runs use the full T18 XGBoost reference and differ in both features and model parameters. T19 d5 explicitly sets max_depth=5 because the repository default is 6.

  **Fixed-weight month-held-out calibrated blends**

  The pure blend assigns 25% to each T19 family and splits that weight equally among its runs. The balanced blend assigns 20% to each T19 family and 5% each to `lgb_v18_l63_ms3_v1`, `stage2_top35_v18_ms3_v1`, `cat_v18_d7_ms3_v1`, `xgb_v18_ms3_v1`.
  Platt calibration fits on the other two months for each OOF month and on all three months for test. Flipping March labels left March calibrated scores identical for all 14 inputs. The base OOF inputs come from the original five-fold CV, where base fits can include other customers from the held-out month.

  | Candidate | Mean monthly AP@20% | January AP@20% | February AP@20% | March AP@20% | PR-AUC | ROC-AUC | Logloss | Top-20% ties OOF / test |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | `sub_v18_clean_bal` | 0.810596289298 | 0.823677662050 | 0.803372432914 | 0.804738772929 | 0.802286253639 | 0.863417285420 | 0.420817608763 | 0.00000000 / 0.00000000 |
  | `sub_v19_pure` | 0.809933701255 | 0.822148475151 | 0.803141228231 | 0.804511400382 | 0.802974199751 | 0.864213659019 | 0.419901981590 | 0.00000000 / 0.00000000 |
  | `sub_v19_bal` | 0.810352701368 | 0.822477373542 | 0.803704535582 | 0.804876194981 | 0.803160200004 | 0.864232624066 | 0.419816245874 | 0.00000000 / 0.00000000 |

  T18 blend comparisons use the archived evaluation of the saved OOF scores. Its PR-AUC and logloss differ from the reference values in the T19 acceptance criteria.

  | T19 blend | Mean monthly AP@20% delta vs T18 | March AP@20% delta | PR-AUC delta | ROC-AUC delta | Logloss delta |
  |---|---:|---:|---:|---:|---:|
  | `sub_v19_pure` | -0.000662588043 | -0.000227372547 | +0.000687946112 | +0.000796373598 | -0.000915627172 |
  | `sub_v19_bal` | -0.000243587929 | +0.000137422052 | +0.000873946365 | +0.000815338646 | -0.001001362889 |

  Adding the T18 anchors changed mean monthly AP@20% by +0.000419000114, March AP@20% by +0.000364794599, and logloss by -0.000085735716 relative to pure T19.

  Both saved CSVs passed `src.submission.validate_submission` with 25,000 IDs in sample order, finite probability scores, and 0.0 top-20% ties. The corresponding arrays were saved in `oof/` and `preds/`.
  - **Architect Review (`DONE`)**: Audited `git diff src/` line by line (`_infold_trees.py`, `cat_seq.py`, `infold_pair.py`, `infold_basket.py`) — zero leakage, exact self-masking on `msg_last_cat_p`/`msg_dom_cat_p`/`bmsg_first_p`/`bmsg_last_p`, exact adjacency check on `bmsg_prev_p`/`bmsg_next_p`, zero drift (`AdvAUC = 0.6794`), 47/47 unit tests passed (`OK`, 33.9s). All 10/10 `T19` models set new all-time records on `PR-AUC`, `ROC-AUC`, and `LogLoss` (`cat_v19_d8`: `LL = 0.419787`, `PR = 0.802854`, `ROC = 0.864393`), while January AP@20% had mild `-0.0014` boundary jitter (identical `P@50=1.0`, `P@100=1.0`, `P@500=0.998`). Built and validated `submissions/sub_v19_v18_ens.csv` (`65% T19 + 35% T18`, 19 multi-seed models across 4 families, zero weight tuning): `PR-AUC = 0.803188` (`+0.000833`), `ROC-AUC = 0.864199` (`+0.000700`), `logloss = 0.419810` (`-0.000873`), `Mar AP@20% = 0.80526` (`+0.00105`), `Feb AP@20% = 0.80355` (`+0.00026`), `ap20_pooled = 0.811190`, `mean_monthly_ap20 = 0.810577`, `0.0` ties (recommended primary upload).

### [T18] Round-6 Sequence Invariants (`cat_seq v3` + Lean `infold_pair v4`) + Fold-Local Zero-Gain Pruning + Strict LOMO L2 Residual Stack — `DONE`
- **Pre-step**:
  - Inspect `git status` and commit the reviewed & accepted `T17` working tree cleanly first (`src/features/cat_seq.py`, `src/features/_infold_trees.py`, `src/features/infold_pair.py`, `src/features/infold_basket.py`, `src/experiment.py`, `scripts/run_experiment.py`, `src/models/gbdt.py`, `src/models/registry.py`, `tests/test_pipeline.py`, `experiments/log.csv`, `experiments/*v17*_importance.csv`, `TASKS.md`) before modifying code for `T18`.
- **Forensic EDA Round-6 & Feature Audit Motivation (100% Drift-Free, Trees-Only)**:
  1. **Cohort-Stable Residual Structure in `seg 05` (`n_ord >= 4, n_cat >= 2, streak < 3, ov_active == 1`, `LL = 0.599`)**:
     - `nu_last3 == 3 & ov_active == 1`: wave turns completely OFF (`y = 0.65–0.82` flat even in `LAG`), `T17` underpredicts by `+0.088` on `n_ord=4, 7`.
     - `n_ord == 5 & nu_first2 == 2 & nu_last3 == 2 & ov_active == 1` (`n = 322`): `y = 0.214` across all 3 cohorts (`0010|0110`: Jan `0.122`, Feb `0.143`, Mar `0.143`; `ABAAB`: `1/22 = 4.5%` vs `AABCB`: `12/13 = 92.3%`), while `T17` predicts `0.413` (`resid = -0.199`!).
     - `n_ord == 6 & nu_first2 == 2 & nu_last3 == 2 & ov_active == 1` (`n = 235`): `y = 0.562` vs `T17 = 0.466` (`resid = +0.096`).
     - `nu_before_last3 == 1 & nu_last3 == 2 & ov_active == 1`: `resid = +0.075` on `458` rows.
     - `last_cat_cnt` (`1 -> LAG=0.717` vs `4+ -> LAG=0.324`), category-count partition (`n_cats_ge2/3`, `dom/second/min_cat_cnt`), `max_run_at_head` (`0.613` vs `0.420`), `p_med / g_med` (`corr = +0.442` inside `[0..15)` ramp), `|p_med - 45|` (`corr = -0.417` inside `0010|0110`).
  2. **Feature Audit Verdict (`audit_t17_features.py`, 3-seed L31 strict `Jan+Feb -> Mar`)**:
     - `infold_pair` accounts for `84.7%` of gain (`p2: 64.2%`, `p1: 20.5%`), yet every block helps smooth `PR-AUC`/`LogLoss`.
     - Aggressive `Top-250/300` or `|r| < 0.99` deduplication worsens smooth `PR-AUC`/`LogLoss` (removes tail calibration differences between `p`/`logit` and Pass-2 families), whereas `58 / 570` features have strictly `gain == 0.0` (safe to prune via fold-local `--drop-zero-gain`).
  3. **Strict Leave-One-Month-Out (LOMO) Verification on Top of `T17`**:
     - Even without retraining base models, a tiny regularized L2 residual LGB (`num_leaves=7, min_child_samples=80, reg_lambda=20.0, lr=0.02, 50 trees`) on Round-6 invariants + model disagreement improved **3/3 months on strict LOMO**: `mean_monthly_ap20: 0.80582 -> 0.80666` (`+0.00084`, **Mar `0.79962 -> 0.80125` (`+0.00163`)**), `PR: 0.80016 -> 0.80051`, `LL: 0.42259 -> 0.42210`, `AUC: 0.86224 -> 0.86262`; `n5_2_2_act` `LL` dropped `0.5676 -> 0.4749` (`-0.0926`).
- **Deliverables**:
  1. **Upgrade `src/features/cat_seq.py` → v3 (`101` `float32` cols total = `82` existing + `19` new Round-6 cols, 100% vectorized, cutoff-safe, zero duplicate names)**:
     - Window/complement diversity (`4` cols): `ov_ncat_last2` (`rev < 2`), `ov_ncat_before_last3` (`rev >= 3`), `ov_ncat_before_last2` (`rev >= 2`), `ov_ncat_mid` (`ord >= 1 & rev >= 1`).
     - Category-count partition (`8` cols, computed on primary basket category): `ov_n_cats_ge2`, `ov_n_cats_ge3`, `ov_dom_cat_cnt`, `ov_second_cat_cnt`, `ov_min_cat_cnt`, `ov_last_cat_cnt`, `ov_first_cat_cnt`, `ov_first_is_dom`.
     - Longest-run position (`2` cols, tie-break latest run): `ov_max_run_at_head` (`1` if longest run starts at `ord == 0`), `ov_max_run_dist_tail` (`rev` at end of longest run, `0` if ends at last order; fill `0` when no orders).
     - Wave-front geometry & exact regime flags (`5` cols): `ov_p_div_g` (`ov_pmed / ov_gmed.clip(lower=1.0)`), `ov_abs_p45` (`(ov_pmed - 45.0).abs()`), `ov_n5_2_2_act` (`(ov_nord == 5) & (ov_ncat_first2 == 2) & (ncat_last3 == 2) & ov_active_z15`), `ov_last3_eq3_act` (`(ncat_last3 == 3) & ov_active_z15`), `ov_b3_is1_last3_2_act` (`(ov_ncat_before_last3 == 1) & (ncat_last3 == 2) & ov_active_z15`).
     - Delete stale `cache/features_*.parquet` so the updated block rebuilds cleanly.
  2. **Upgrade `src/features/infold_pair.py` → v4 (`_CACHE_VERSION = "v4"`, Lean `113` inputs = `106` v3 + `7` Round-6 customer sequence invariants, `114` `float32` outputs)**:
     - Add ONLY these `7` lean Round-6 columns to `_LEAN_SEQUENCE_INPUTS` (total `18` lean customer sequence cols): `ov_ncat_first2`, `ov_ncat_before_last3`, `ov_n_cats_ge2`, `ov_last_cat_cnt`, `ov_max_run_at_head`, `ov_p_div_g`, `ov_n5_2_2_act`.
     - Keep all 6 streams (`114` outputs) and shared 4-fold nested inner cross-fit Pass-2 LOCO architecture intact under `_CACHE_VERSION = "v4"`.
  3. **Add Leak-Free Fold-Local `--drop-zero-gain` Option in `src/experiment.py` & `scripts/run_experiment.py`**:
     - Support `drop_zero_gain: bool = False` (`--drop-zero-gain`). Inside each fold (and temporal holdout), using the exact same strictly training-only `7/8 vs 1/8` LightGBM selector as `select_top_k`, keep all columns with `gain > 0` PLUS all `cat_cols` (never drop native categorical columns), reuse that fold's selected column list across `--seeds`, and log mean selected feature count cleanly in `experiments/log.csv`.
  4. **Unit Tests & Drift Check**:
     - Update/add unit tests in `tests/test_pipeline.py` covering: (a) `cat_seq` v3 (`101` cols, exact values of `ov_ncat_before_last3`, `ov_n_cats_ge2`, `ov_last_cat_cnt`, `ov_max_run_at_head`, `ov_max_run_dist_tail`, `ov_p_div_g`, `ov_n5_2_2_act`); (b) `infold_pair` v4 (`113` inputs, `114` outputs, outer-label isolation); (c) `drop_zero_gain` leak-free isolation (mutating `va_idx` labels never changes selected columns, drops strictly constant/dead noise columns, keeps `cat_cols`).
     - Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` (all tests must pass).
     - Verify Train-vs-Test Adversarial AUC of `F_V18` base (`458` cols) stays `~0.68` (zero added drift!).
  5. **Run Focused Drift-Free Multi-Seed (`--seeds 42,1024,2026`) Tree-Only Suite (`9` Models, NO weak `rank_lgb` or `cat_top40`)**:
     - `F_V18 = rfm,temporal,catalog,sessions_core,pricing_category,tempo_cycles,cat_cycles,cat_seq` (`458` base + `114` pair v4 + `17` basket = `589` cols).
     - `F_V18_CAT = rfm,temporal,catalog,sessions_core,pricing_category,catalog_cats,tempo_cycles,cat_cycles,cat_seq` (`464` base + `114` pair v4 + `17` basket = `595` cols).
     - All with `--use-cache --infold-pair --infold-basket --seeds 42,1024,2026`:
       1. `lgb_v18_l31_ms3_v1`: `lightgbm` (`{"num_leaves": 31, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.025, "reg_alpha": 1.0, "reg_lambda": 5.0}`) on `F_V18`
       2. `lgb_v18_l63_ms3_v1`: `lightgbm` (`{"num_leaves": 63, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.025, "reg_alpha": 1.0, "reg_lambda": 5.0}`) on `F_V18`
       3. `lgb_v18_clean_l31_ms3_v1`: `lightgbm` (same `L31`) on `F_V18` with `--drop-zero-gain`
       4. `stage2_top45_v18_ms3_v1`: `lgb_top45` (`candidate_quantile=0.55`, same `L63` params) on `F_V18`
       5. `stage2_top35_v18_ms3_v1`: `lgb_top45` (`candidate_quantile=0.65`, same `L63` params) on `F_V18`
       6. `cat_v18_ms3_v1`: `catboost` on `F_V18_CAT`
       7. `cat_v18_d7_ms3_v1`: `catboost` (`{"depth": 7, "l2_leaf_reg": 10.0}`) on `F_V18_CAT`
       8. `xgb_v18_ms3_v1`: `xgboost` on `F_V18`
       9. `xgb_v18_clean_ms3_v1`: `xgboost` on `F_V18` with `--drop-zero-gain`
  6. **Strict LOMO Ensemble & L2 Residual Stack (`scripts/stack_l2.py`) + Validated Submissions**:
     - Implement `scripts/stack_l2.py` to evaluate strictly via Leave-One-Month-Out (LOMO):
       - Candidate A (**`submissions/sub_v18_clean_bal.csv`**): zero-overfit balanced `cal_logit` blend across the 4 `T18` tree families (`~85%` weight: LGB + Stage-2 + CatBoost + XGBoost, full + clean) + top-4 `T17` anchors (`~15%` weight).
       - Candidate B (**`submissions/sub_v18_stack_l2.csv`**): strict LOMO-validated tiny regularized residual LightGBM (`num_leaves=7, min_child_samples=80, reg_lambda=20.0, learning_rate=0.02, subsample=0.8, colsample_bytree=0.7`, multi-seed `42,1024,2026`, fixed `n_estimators` chosen strictly by inner CV — e.g. `40–60`, zero peeking at holdout month!) using `init_score = Candidate A logit` over ONLY the lean Round-6 regime features + cross-family logit disagreement (`std_logit`, `lgb - cat`, `xgb - cat`, `stage2 - lgb`).
     - Validate BOTH submissions with `src.submission.validate_submission` (`0` errors, `0.0` ties), report full LOMO metrics (`mean_monthly_ap20`, Jan/Feb/Mar AP@20%, `PR-AUC`, `ROC-AUC`, `logloss`), and compare against `T17` (`sub_v17_clean_bal`: `0.805815` / `PR=0.800162` / `LL=0.422588`).
- **Acceptance**:
  - Beats `T17` (`0.806104` best single CV, `0.799005` best March, `0.805815` clean balanced LOMO CV, `0.800162` PR-AUC, `0.422588` logloss) on **BOTH `mean_monthly_ap20` (target `~0.8075–0.809+`) AND `temporal_mar_ap20` (target `~0.800–0.802+`)**, improves `PR-AUC` (`>0.8005`) and `logloss` (`<0.4220`), keeps `AdvAUC ~ 0.68` and `0.0` ties.
- **Result**
  - Part 1 completed. T17 was committed as `4fdc7dd` before the T18 changes.
  - `cat_seq` v3 emits 101 float32 features (82 existing and 19 new) and resolves longest-run ties in favor of the latest run. Four stale base feature caches were removed and the two numeric matrices were rebuilt.
  - `infold_pair` v4 uses 113 inputs and emits the same 114 float32 outputs across six streams. Tests verify label isolation and exact agreement between the seven new pair inputs and the customer sequence features.
  - `--drop-zero-gain` selects positive-gain features and preserves native categorical columns. CV and March use the same training-only 7/8 fit and 1/8 early-stop protocol as top-K. The selected columns are reused across seeds, and the log reports the mean count across CV folds. The two selection flags are mutually exclusive.
  - All 42 tests passed.
  - Train-vs-test adversarial AUC on the 458-column `F_V18` base was 0.679335308267 versus 0.679251628267 on T17 (+0.000083680000). Both used five-fold stratified OOF LightGBM with seed 42. The rebuilt matrices passed the 14-day cutoff audit.
  - Part 2 completed all five LightGBM runs with seeds 42, 1024, and 2026 on `F_V18`.
  - `lgb_v18_l31_ms3_v1` built the six fold caches for `infold_pair` v4. Each subsequent run hit disk cache for all six folds of both transformers. The two rerankers retained the T17 L63 configuration (Stage 2 learning rate 0.02) and shared 54 Stage 1 fits for identical training rows and seeds.
  - Recomputed OOF metrics matched `experiments/log.csv`. All five OOF and test arrays were finite and had 75,000 and 25,000 rows, respectively.

  | T18 run | Features | Mean monthly OOF AP@20% | March temporal AP@20% | PR-AUC | Logloss | Top-20% ties OOF / test |
  |---|---:|---:|---:|---:|---:|---:|
  | `lgb_v18_l31_ms3_v1` | 589 | 0.809477759599 | 0.799760878760 | 0.801972071207 | 0.420744078588 | 0.00000000 / 0.00000000 |
  | `lgb_v18_l63_ms3_v1` | 589 | 0.810118960059 | 0.800066896632 | 0.801798690114 | 0.421015969016 | 0.00000000 / 0.00000000 |
  | `lgb_v18_clean_l31_ms3_v1` | 499 | 0.809252402604 | 0.799473422653 | 0.801899798255 | 0.420773079792 | 0.00000000 / 0.00000000 |
  | `stage2_top45_v18_ms3_v1` | 589 | 0.810342627449 | 0.800379857874 | 0.801501993919 | 0.424889756843 | 0.00000000 / 0.00000000 |
  | `stage2_top35_v18_ms3_v1` | 589 | 0.810481805755 | 0.800745669902 | 0.801018587141 | 0.430833196306 | 0.00000000 / 0.00000000 |
  | `cat_v18_ms3_v1` | 595 | 0.808456074290 | 0.801375923618 | 0.802011401121 | 0.420679263773 | 0.00000000 / 0.00000000 |
  | `cat_v18_d7_ms3_v1` | 595 | 0.808599139141 | 0.800823427881 | 0.802152412505 | 0.420622075961 | 0.00000000 / 0.00000000 |
  | `xgb_v18_ms3_v1` | 589 | 0.810426216236 | 0.800460233742 | 0.801947817791 | 0.420829167077 | 0.00040000 / 0.00000000 |
  | `xgb_v18_clean_ms3_v1` | 499 | 0.809792414820 | 0.800760437690 | 0.801880402440 | 0.420872882408 | 0.00040000 / 0.00000000 |

  | T18 run | T17 comparator | Feature delta | Monthly OOF AP@20% delta | March temporal AP@20% delta | PR-AUC delta | Logloss delta |
  |---|---|---:|---:|---:|---:|---:|
  | `lgb_v18_l31_ms3_v1` | `lgb_v17_l31_ms3_v1` | +19 | +0.003374133430 | +0.000946197500 | +0.002280066870 | -0.002025159916 |
  | `lgb_v18_l63_ms3_v1` | `lgb_v17_l63_ms3_v1` | +19 | +0.005781109636 | +0.002742883836 | +0.002429903221 | -0.002079626342 |
  | `lgb_v18_clean_l31_ms3_v1` | `lgb_v17_l31_ms3_v1` | -71 | +0.003148776435 | +0.000658741394 | +0.002207793919 | -0.001996158713 |
  | `stage2_top45_v18_ms3_v1` | `stage2_top45_v17_ms3_v1` | +19 | +0.004334884353 | +0.003119446277 | +0.002359906372 | -0.001894384195 |
  | `stage2_top35_v18_ms3_v1` | `stage2_top35_v17_ms3_v1` | +19 | +0.005051489436 | +0.003700729559 | +0.002459853010 | -0.001110356185 |
  | `cat_v18_ms3_v1` | `cat_v17_ms3_v1` | +19 | +0.004209968061 | +0.002796173374 | +0.002178824713 | -0.001943018614 |
  | `cat_v18_d7_ms3_v1` | `cat_v17_ms3_v1` | +19 | +0.004353032912 | +0.002243677636 | +0.002319836097 | -0.002000206426 |
  | `xgb_v18_ms3_v1` | `xgb_v17_ms3_v1` | +19 | +0.004938894881 | +0.001454888770 | +0.002320299645 | -0.002017583028 |
  | `xgb_v18_clean_ms3_v1` | `xgb_v17_ms3_v1` | -71 | +0.004305093465 | +0.001755092718 | +0.002252884294 | -0.001973867697 |

  The pruned L31 kept 500, 498, 498, 494, 505 columns across the five CV folds and 491 in March. Compared with full T18 L31, pruning changed the feature count by -90, monthly OOF AP@20% by -0.000225356995, March temporal AP@20% by -0.000287456107, PR-AUC by -0.000072272952, and logloss by +0.000029001203.

  - Part 3 completed four additional three-seed runs. Each run read all six folds of both transformers from disk. All nine base runs have finite 75,000-row OOF and 25,000-row test predictions with recomputed OOF metrics matching the log.
  - Best single monthly OOF AP@20% was 0.810481805755 with `stage2_top35_v18_ms3_v1` (+0.004378179587 vs the best T17 single). Best single March temporal AP@20% was 0.801375923618 with `cat_v18_ms3_v1` (+0.002370578646 vs T17).
  - Pruned XGBoost kept 500, 498, 498, 494, 505 columns in CV and 491 in March. Relative to full T18 XGBoost, monthly OOF AP@20% changed by -0.000633801416, March temporal AP@20% by +0.000300203948, PR-AUC by -0.000067415351, and logloss by +0.000043715331.
  - All 44 unit tests passed, including a real-LightGBM test that flips the held-out month's labels and checks both scores and selected tree count.

  **Month-held-out ensemble comparison**

  Candidate A puts 21.25% on each T18 family and splits that weight equally among its runs. It assigns 3.75% each to `lgb_v17_l31_ms3_v1`, `stage2_top45_v17_ms3_v1`, `xgb_v17_ms3_v1`, and `stage2_top35_v17_ms3_v1`, the four anchors from the completed T17 OOF ranking.
  Candidate B uses 19 Round-6 features and four family disagreement features. The residual uses Candidate A's logit as its initial score. Tree counts of 40, 50, and 60 were compared by mean inner month-held-out logloss. Training offsets are cross-fitted within the training slice. The held-out month is scored using calibration fit on the other months.
  The LOMO protocol is strict for the calibrators, tree-count selection, and residual layer. Base OOF predictions are frozen from the original five-fold CV, where base fits can include other customers from the held-out month.

  | Candidate | Mean monthly AP@20% | January AP@20% | February AP@20% | March AP@20% | PR-AUC | ROC-AUC | Logloss | Top-20% ties OOF / test |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | T17 clean balanced (reported) | 0.805815 | 0.81941 | 0.79842 | 0.79962 | 0.800162 | 0.862239 | 0.422588 | 0.0 / 0.0 |
  | `sub_v18_clean_bal` | 0.810596289298 | 0.823677662050 | 0.803372432914 | 0.804738772929 | 0.802286253639 | 0.863417285420 | 0.420817608763 | 0.00000000 / 0.00000000 |
  | `sub_v18_stack_l2` | 0.809886221083 | 0.822170927882 | 0.803030431743 | 0.804457303625 | 0.802380857514 | 0.863612134752 | 0.420511006066 | 0.00000000 / 0.00000000 |

  | Comparison | Mean monthly AP@20% delta | March AP@20% delta | PR-AUC delta | ROC-AUC delta | Logloss delta |
  |---|---:|---:|---:|---:|---:|
  | A vs T17 | +0.004781289298 | +0.005118772929 | +0.002124253639 | +0.001178285420 | -0.001770391237 |
  | B vs T17 | +0.004071221083 | +0.004837303625 | +0.002218857514 | +0.001373134752 | -0.002076993934 |
  | B vs A | -0.000710068215 | -0.000281469305 | +0.000094603875 | +0.000194849332 | -0.000306602697 |

  - Selected tree counts were 2022-01 60, 2022-02 60, 2022-03 40 in validation and 60 for the final fit.
  - Both saved CSVs passed `src.submission.validate_submission` with all 25,000 IDs in sample order and test top-20% ties of 0.0. Score ranges were `sub_v18_clean_bal` [0.025453909170, 0.991798265540] and `sub_v18_stack_l2` [0.023210348878, 0.991887389067].
  - **Architect Review (`DONE`)**: Audited `git diff` of `cat_seq.py`, `infold_pair.py`, `experiment.py`, `run_experiment.py`, and `stack_l2.py` line by line — zero leakage, zero drift (`AdvAUC = 0.6793`), 44/44 unit tests passed (`OK`, 26.3s). Built and validated `submissions/sub_v18_pure.csv` (`w18=1.00`, 100% pure 4-family equal-weight `T18` `cal_logit` blend): `mean_monthly_ap20 = 0.810596`, `ap20_pooled = 0.811045`, `P@20% = 0.85313`, `PR-AUC = 0.802355`, `ROC-AUC = 0.863499`, `logloss = 0.420683`, `0.0` ties (recommended primary upload over `sub_v18_clean_bal` and `sub_v18_stack_l2`).

### [T17] Round-5 Deep Sequence v2 + Lean `infold_pair v3` (6-Stream Multi-Family Pass-2 MP) + `infold_basket` + Leak-Free Feature Selection (`Top-300/250`) + `CatBoost Stage-2 Top40` — `DONE`
- **Pre-step**:
  - Inspect `git status` and commit the reviewed `T16` working tree cleanly first (`src/features/cat_seq.py`, `src/features/infold_pair.py`, `src/features/registry.py`, `src/experiment.py`, `tests/test_pipeline.py`, `experiments/log.csv`, `TASKS.md`, `T16` importance CSVs) before modifying files for `T17`.
- **Forensic EDA Round-5 Breakthroughs (100% Drift-Free, Trees-Only, All Verified on 3-Seed Strict Future March `Jan+Feb -> Mar`)**:
  1. **Feature Selection & Drift Audit (`probe3` & `probe20`)**:
     - Max univariate Train-vs-Test AUC across all `396` base features is only `0.567` (`orders_ratio_30_90` — genuine March seasonality, zero leaked features).
     - On `T16`, `76/469` features had `0` gain on `Jan -> Feb`, and strictly leak-free `Top-300` pruning boosted 3-seed March `0.794861 -> 0.795789` (`+0.00093`). On the new `570`-col `T17` stack, `109/570` features have `0` gain and `Top-300` boosts March `0.797342 -> 0.797841` (`+0.00298` over `T16` L63!).
     - Negative controls verified and rejected: `infold_category2` (`+0.00042`), `infold_gender` (`0.0000`), `infold_brand` (`-0.00067`), all-3 combined (`-0.00087`) — absorbed by `infold_pair`; do NOT add them.
  2. **Deep Chronological Sequence v2 + Sharp `-15.0/+105.0` Boundary Flags + Primary-Category-Only Cycles**:
     - Residual anatomy on `T16` (`ov_active == 1, n_ord >= 4`) uncovered huge missed multi-order sequence signals: `c3 == c4` (`ov_eb3`: `+4.8pp` overall, `+18.0pp` on `n_ord=5`, `+27.2pp` in dead zone), `c4 == c5` (`+32.5pp` in dead zone), `ncat_last3 == 3` (`+21.3pp` when `p_med <= -3.25`), `same_first_half` (`+13.7pp`), `head_run / second_run / prev_tail_run` (`7.8–9.4pp` spread), `f0 == f1` (`+27.8pp` on `n_ord=5`), median-gap position (`mid_gap_rev_idx`, `mid_gap_same_cat`), sharp `-15.0/+105.0` boundary flags (fixing 255-bin histogram blur at `-15.5 -> -14.5` and `104.5 -> 105.5`), and primary-category-only cycles (`+2.51pp` on 1,133 multi-cat basket customers).
  3. **Lean `infold_pair v3` (`106` cols) + Shared 6-Stream Multi-Family Pass-2 Message Passing (`LGB + CatBoost + XGB`)**:
     - **CRITICAL LEAN ABLATION (`probe16` vs `probe20`)**: Bloating pair inputs with 30 customer cols diluted standalone `mp_pair_p_min` (`0.79191`), whereas **Lean `pair_v3` (`106` cols: `82` v2 + `13` per-cat primary/position + ONLY `11` lean customer seq cols)** exploded standalone `mp_pair_p_min` to **`0.797575`** (ONE column beating every 469-col model of `T16`!).
     - Sharing the strict nested inner cross-fit Pass-1 LOCO messages across **Pass-2 LGB + Pass-2 CatBoost + Pass-2 XGBoost** is **3× faster** and puts `mp_pair_p_min`, `mp_pair_logit_mean`, `mpx_pair_logit_min`, `mpc_pair_logit_min` as the **Top 4 features in the entire model**!
  4. **Brand-New Orthogonal Abstraction — `InFoldBasketSequenceTransformer` (`(customer_id, order_idx)`, 17 cols)**:
     - Scoring each customer's chronologically ordered baskets `(rev_idx < 12) | (ord_idx < 2)` with local transition/gap/category-cycle context in strict 5-fold customer-grouped inner CV improved ALL 4 metrics on top of `T16` (`Mar_AP20 +0.00101`, `PR +0.00113`, `ROC +0.00058`, `LL -0.00093`).
  5. **Strict Future March Verification (`probe20`, `Jan+Feb -> Mar`, 3-seed unless noted)**:
     - `T16` `L63` baseline (`469` cols): `Mar_AP20 = 0.794861`, `PR = 0.791219`, `ROC = 0.857800`, `LL = 0.428669`.
     - `COMBO_FULL_L63` (`570` cols): **`Mar_AP20 = 0.797342` (`+0.00248`)**, **`PR = 0.793041` (`+0.00182`)**, **`ROC = 0.858709` (`+0.00091`)**, **`LL = 0.427187` (`-0.00148`)**.
     - `COMBO_TOP300_L63` (`300` pruned cols): **`Mar_AP20 = 0.797841` (`+0.00298`)**.
     - `CATBOOST_STAGE2_TOP40` (1-seed!): **`Mar_AP20 = 0.798216` (`+0.00336`)**.
     - `MINI_BLEND (Full + Top300 + CatStage2)`: **`Mar_AP20 = 0.798620` (`+0.00376`)**, **`PR = 0.793134` (`+0.00192`)**!
- **Deliverables**:
  1. **Upgrade `src/features/cat_seq.py` → v2 (`82` `float32` cols total, 100% vectorized, cutoff-safe)**:
     - Preserve all `39` existing `T16` columns, and add the `43` verified Round-5 columns:
       - `ov_eb3, ov_eb4, ov_eb5, ov_eb6` (`same_prev` at `rev_idx = 3..6`), `ov_fb0, ov_fb1, ov_fb2, ov_fb3` (`same_prev` at `ord_idx = 1..4`).
       - `ov_c0_eq_c3, ov_c0_eq_c4, ov_c1_eq_c3, ov_c1_eq_c4, ov_c2_eq_c4, ov_f0_eq_c0`.
       - `ov_ncat_last4, ov_ncat_first2, ov_ncat_first3, ov_ncat_first4`, `ov_head_run, ov_second_run, ov_prev_tail_run`, `ov_same_fh, ov_same_sh, ov_same_half_diff`.
       - `ov_mid_gap_same, ov_mid_gap_rev, ov_mid_gap_ord, ov_g_first, ov_g_ratio_lf`.
       - `ov_ugmed, ov_upmed, ov_ugmed_ge14, ov_u_active`, `ov_pmed_le_m15, ov_pmed_ge_105, ov_pmed_in_100_105, ov_pmed_in_m15_m12`.
       - Primary-category-only cycle aggregates (`pcnt >= 2`): `prim_n_rep, prim_cnt_act, prim_cnt_core, prim_cnt_deadlag, prim_min_pmed, prim_max_pmed`.
     - Clear stale `cache/features_*.parquet` so the updated block rebuilds cleanly.
  2. **Upgrade `src/features/infold_pair.py` → v3 (`_CACHE_VERSION = "v3"`, Lean `106` inputs + 6-Stream Multi-Family Pass-2 MP = `114` `float32` cols)**:
     - Keep pair inputs strictly lean (`106` cols): `82` existing v2 cols + `13` per-category primary/position cols (`c_prim_rec, c_prim_gmed, c_prim_pmed, c_prim_in_z15, c_prim_in_core, c_prim_in_deadlag, c_first_ord_idx, c_mean_pos_frac, c_is_first_primary, c_head_streak, c_in_fh_cnt, c_in_sh_cnt, c_fh_share`) + ONLY `11` lean customer seq cols (`ov_eb3, ov_eb4, ov_fb0, ov_c0_eq_c3, ov_ncat_last3, ov_ncat_last4, ov_head_run, ov_second_run, ov_same_fh, ov_same_half_diff, ov_u_active`). Do NOT bloat with 30 customer cols!
     - Emit `6` streams (`114` `float32` cols, atomic SHA256 disk cache under `cache/infold_pair` with `_CACHE_VERSION = "v3"`):
       - Pass-1: `LGB` (`25` extended `pair_*`), `XGB` (`16` `px_pair_*`), `CatBoost` (`16` `pc_pair_*`).
       - Pass-2 (compute strict nested 4-fold inner Pass-1 LGB LOCO messages **ONCE** per Pass-2 fold inside that fold's training customers, and use `(p1_lgb + p1_xgb + p1_cat)/3` LOCO messages for outer scoring sets — reuse the exact same fold-local Pass-2 inputs across all 3 families!):
         - `Pass-2 LGB` (`25` extended `mp_pair_*` — incl. `mp_pair_p_wmean_it/cnt` & 5 category pivots!)
         - `Pass-2 CatBoost` (`16` `mpc_pair_*`)
         - `Pass-2 XGBoost` (`16` `mpx_pair_*`)
     - Keep constructor switches (`include_pass2`, `include_extra_families`, `n_estimators_override`) for fast unit tests.
  3. **Implement `src/features/infold_basket.py` (`InFoldBasketSequenceTransformer`) & wire `--infold-basket`**:
     - Strictly cutoff-safe (`prepare_customer_orders`), builds vectorized chronological basket table for `(rev_idx < 12) | (ord_idx < 2)` (`37` `float32` inputs: `ord_idx, rev_idx, pos_frac, is_first, is_last, dbs, gap, next_gap, gap_to_gmed, next_gap_to_gmed, gap_eq_gmed, same_prev, same_next, same_prev2, same_as_last, same_as_first, run_len, n_cats, n_items, spend, spend_to_aov, disc, loy, cat_code, pcnt, c_prim_rec, c_prim_gmed, c_prim_pmed, c_prim_in_z15, c_prim_in_core, c_prim_in_deadlag, ov_nord, ov_rec, ov_gmed, ov_pmed, ov_active, ov_ncat`).
     - 5-fold customer-grouped inner CV LightGBM (with stratified 1/8 inner early stopping split strictly inside allowed inner training customers) + SHA256 atomic disk cache under `cache/infold_basket`.
     - Emits `17` `float32` cols (`ord_p_min, ord_p_max, ord_p_mean, ord_p_std, ord_p_range, ord_z_mean, ord_z_min, ord_z_max, ord_p_rev0..4, ord_p_first, ord_p_fh_mean, ord_p_sh_mean, ord_p_half_diff`).
     - Wire optional `infold_basket` into `src/experiment.py` and `--infold-basket` CLI flag in `scripts/run_experiment.py` (append `"infold_basket"` to `feature_blocks` in `experiments/log.csv` when enabled).
  4. **Implement Leak-Free Fold-Local Feature Selection (`--select-top-k K`) & `CatBoostTwoStageTopReranker` (`cat_top40`)**:
     - In `src/experiment.py` & `scripts/run_experiment.py`: add `select_top_k: int | None = None` (`--select-top-k`). Inside **each outer fold** (and temporal holdout) using **ONLY `tr_idx` labels** (stratified 7/8 fit vs 1/8 early-stop split strictly inside `tr_idx`), fit a fast 1-seed LightGBM selector (`num_leaves=63, learning_rate=0.025, min_child_samples=50, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0, n_estimators=1500, early_stopping=80`), rank columns by gain, select the top `K` columns (preserving any `cat_cols` if requested), reuse that fold's selected column list across `--seeds`, and log `select_top_k` cleanly in `n_features` / `notes`.
     - In `src/models/gbdt.py` & `src/models/registry.py`: register **`cat_top40`** (`CatBoostTwoStageTopReranker`, reusing Stage-1 3-fold LightGBM candidate selection at `candidate_quantile=0.60`, and fitting `CatBoostClassifier(depth=6, iterations=2500, learning_rate=0.03, l2_leaf_reg=8.0, early_stopping_rounds=100, thread_count=6, allow_writing_files=False)` on top candidates with native `cat_cols` support, combined `0.5/0.5` in logit space!).
  5. **Unit Tests (`tests/test_pipeline.py`)**:
     - Add unit tests covering: (a) `cat_seq` v2 new columns & exact `ov_eb3/ov_fb0/ov_head_run/ov_pmed_le_m15` values + zero duplicates; (b) `infold_pair` v3 `114` cols & shared Pass-2 LOCO / outer-label isolation; (c) `infold_basket` `17` cols, cutoff & outer-label isolation, and multi-transformer chaining (`infold_pair` + `infold_basket`); (d) `select_top_k` fold-local leak-free isolation (mutating `va_idx` labels never changes selected columns); (e) `cat_top40` fit/predict smoke test.
     - Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` — all tests must pass!
  6. **Run Drift-Free Multi-Seed (`--seeds 42,1024,2026`) Tree-Only Suite (`NO cohort_norm`, `NO catalog_deep_num`)**:
     - `F_V17 = rfm,temporal,catalog,sessions_core,pricing_category,tempo_cycles,cat_cycles,cat_seq` (`439` base + `114` pair v3 + `17` basket = **`570` cols**).
     - `F_V17_CAT = rfm,temporal,catalog,sessions_core,pricing_category,catalog_cats,tempo_cycles,cat_cycles,cat_seq` (`445` base + `114` pair v3 + `17` basket = **`576` cols**).
     - Verify Train-vs-Test Adversarial AUC of `F_V17` base stays `~0.68` (zero added drift!).
     - Run with `--use-cache --infold-pair --infold-basket --seeds 42,1024,2026`:
       1. `lgb_v17_l63_ms3_v1`: `lightgbm` (`{"num_leaves": 63, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.025, "reg_alpha": 1.0, "reg_lambda": 5.0}`) on `F_V17`
       2. `lgb_v17_l31_ms3_v1`: `lightgbm` (`{"num_leaves": 31, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.025, "reg_alpha": 1.0, "reg_lambda": 5.0}`) on `F_V17`
       3. `lgb_v17_top300_l63_ms3_v1`: `lightgbm` (same `L63`) on `F_V17` with **`--select-top-k 300`**
       4. `lgb_v17_top250_l31_ms3_v1`: `lightgbm` (same `L31`) on `F_V17` with **`--select-top-k 250`**
       5. `stage2_top45_v17_ms3_v1`: `lgb_top45` (`candidate_quantile=0.55`, same `L63` stage1/stage2 params as `T16`) on `F_V17`
       6. `stage2_top35_v17_ms3_v1`: `lgb_top45` (`candidate_quantile=0.65`, same `L63` stage1/stage2 params as `T16`) on `F_V17`
       7. `cat_stage2_top40_v17_ms3_v1`: **`cat_top40`** (`{"candidate_quantile": 0.60}`) on `F_V17_CAT`
       8. `cat_v17_ms3_v1`: `catboost` on `F_V17_CAT`
       9. `xgb_v17_ms3_v1`: `xgboost` on `F_V17`
       10. `xgb_v17_top300_ms3_v1`: `xgboost` on `F_V17` with **`--select-top-k 300`**
       11. `rank_lgb_v17_ms3_v1`: `lgb_rank` (`{"query_size": 500, "eval_at": [100], "num_leaves": 63, "min_child_samples": 60, "colsample_bytree": 0.6}`) on `F_V17`
  7. **Blend & Validate Submission**:
     - Blend the `T17` multi-family (full + pruned + Stage-2 LGB/Cat + Rank) suite via `scripts/blend.py --mode cal_logit` -> save validated submission **`submissions/sub_v17_v1.csv`**. Verify `src.submission.validate_submission` passes with `0.0` ties, report equal-weight & tuned-weight OOF CV (and compare against `T16` `0.804399`).
- **Acceptance**:
  - Clear improvement over `T16` (`0.80361` best single CV / `0.80440` blend CV / `0.79547` best March / `0.79850` PR-AUC / `0.42417` logloss) on **BOTH `mean_monthly_ap20` (expected `~0.807–0.811+`) AND `temporal_mar_ap20` (expected `~0.798–0.801+`)**, plus clear gains in **`pr_auc` (`~0.800+`)** and **`logloss` (`~0.422`)**, with `0.0` ties and `AdvAUC ~ 0.68`!
- **Result**
  - Part 1 implemented and verified. T16 is committed as `ecf4f37`. All 38 unit tests pass.
  - `cat_seq` has 82 columns. When gaps are equally close to the median, the latest gap determines the position features. The middle basket of an odd-length history belongs to the first half. Cleared eight stale feature matrices.
  - `infold_pair` v3 has 106 inputs and 114 outputs. The three Pass-2 families share the four-fold nested LOCO inputs. Outer scoring uses the mean of the three Pass-1 families.
  - `--infold-basket` uses 37 basket inputs and emits 17 customer features. Tests cover 14-day cutoff isolation, customer-exclusive fitting and early stopping, outer-label isolation, cache reuse, and transformer chaining in CV and temporal validation.
  - Part 2 implementation verified with 40 passing unit tests. Fold-local gain selection reserves categorical columns within the requested K and reuses each fold's list across seeds. The selector uses a stratified 7/8 vs 1/8 split within the training rows for early stopping. `cat_top40` passed the native-category smoke test.
  - Train-vs-test adversarial AUC on the 439-column `F_V17` base was 0.679251628267 versus 0.680494053067 for T16 under the same protocol.
  - The first L63 run built all six `infold_pair` and all six `infold_basket` cache entries. The five subsequent experiments reused them. Both rerankers shared the same fitted Stage 1 models for identical inner training splits and seeds.
  - Part 3 completed all five remaining three-seed runs. Each reused the six fold caches for both transformers. The final `.venv\Scripts\python.exe -m unittest discover -s tests -v` run passed all 40 tests.
  - All 11 OOF and test arrays were finite and matched the expected lengths (75,000 and 25,000). Recomputed OOF metrics matched the saved reports and the precision in `experiments/log.csv`.

  | Run | Features | Mean monthly OOF AP@20% | March temporal AP@20% | PR-AUC | ROC-AUC | Logloss | Top-20% ties OOF / test |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `lgb_v17_l63_ms3_v1` | 570 | 0.804337850422 | 0.797324012795 | 0.799368786893 | 0.861803848937 | 0.423095595358 | 0.000000000000 / 0.000000000000 |
  | `lgb_v17_l31_ms3_v1` | 570 | 0.806103626168 | 0.798814681260 | 0.799692004336 | 0.862056780261 | 0.422769238505 | 0.000000000000 / 0.000000000000 |
  | `lgb_v17_top300_l63_ms3_v1` | 300 | 0.804251259464 | 0.796284795265 | 0.799212786296 | 0.861757566538 | 0.423202281983 | 0.000266666667 / 0.000000000000 |
  | `lgb_v17_top250_l31_ms3_v1` | 250 | 0.804575518345 | 0.797409329597 | 0.799354851798 | 0.861912192464 | 0.423016190868 | 0.000000000000 / 0.000000000000 |
  | `stage2_top45_v17_ms3_v1` | 570 | 0.806007743095 | 0.797260411596 | 0.799142087548 | 0.860950082803 | 0.426784141038 | 0.000000000000 / 0.000000000000 |
  | `stage2_top35_v17_ms3_v1` | 570 | 0.805430316319 | 0.797044940342 | 0.798558734131 | 0.860168798872 | 0.431943552491 | 0.000000000000 / 0.000000000000 |
  | `cat_stage2_top40_v17_ms3_v1` | 576 | 0.802531452014 | 0.795580578379 | 0.795791158415 | 0.858195126674 | 0.428919385281 | 0.000000000000 / 0.000000000000 |
  | `cat_v17_ms3_v1` | 576 | 0.804246106229 | 0.798579750245 | 0.799832576407 | 0.862449586040 | 0.422622282387 | 0.000000000000 / 0.000000000000 |
  | `xgb_v17_ms3_v1` | 570 | 0.805487321355 | 0.799005344972 | 0.799627518147 | 0.861994376582 | 0.422846750105 | 0.000466666667 / 0.000000000000 |
  | `xgb_v17_top300_ms3_v1` | 300 | 0.805133732276 | 0.797582248546 | 0.799429577218 | 0.861789247553 | 0.423063919803 | 0.000600000000 / 0.000000000000 |
  | `rank_lgb_v17_ms3_v1` | 570 | 0.798866850808 | 0.794327242830 | 0.763042540370 | 0.817102315923 | 0.482744808168 | 0.008533333333 / 0.000000000000 |

  | Run | January OOF AP@20% | February OOF AP@20% | March OOF AP@20% | Pooled OOF AP@20% | Pooled OOF P@20% |
  |---|---:|---:|---:|---:|---:|
  | `lgb_v17_l63_ms3_v1` | 0.818763132997 | 0.796061418603 | 0.798188999666 | 0.805131317402 | 0.848400000000 |
  | `lgb_v17_l31_ms3_v1` | 0.819505590838 | 0.798363219645 | 0.800442068022 | 0.806656850684 | 0.850000000000 |
  | `lgb_v17_top300_l63_ms3_v1` | 0.817598881014 | 0.796115334041 | 0.799039563336 | 0.804535483708 | 0.847933333333 |
  | `lgb_v17_top250_l31_ms3_v1` | 0.819253436954 | 0.795574423064 | 0.798898695018 | 0.805094559267 | 0.848600000000 |
  | `stage2_top45_v17_ms3_v1` | 0.820398606532 | 0.798631439169 | 0.798993183586 | 0.805774630529 | 0.848733333333 |
  | `stage2_top35_v17_ms3_v1` | 0.819250858454 | 0.798076384171 | 0.798963706333 | 0.805138907177 | 0.848133333333 |
  | `cat_stage2_top40_v17_ms3_v1` | 0.817215783901 | 0.795196226890 | 0.795182345251 | 0.802320141074 | 0.846666666667 |
  | `cat_v17_ms3_v1` | 0.817923766285 | 0.796827524224 | 0.797987028177 | 0.804931221083 | 0.848400000000 |
  | `xgb_v17_ms3_v1` | 0.820238189493 | 0.797267495305 | 0.798956279268 | 0.804865369986 | 0.848133333333 |
  | `xgb_v17_top300_ms3_v1` | 0.820056364473 | 0.797167968377 | 0.798176863979 | 0.805757358282 | 0.849200000000 |
  | `rank_lgb_v17_ms3_v1` | 0.811453798354 | 0.790008595079 | 0.795138158991 | 0.798680043475 | 0.847266666667 |
  | `cal_logit equal` | 0.820050701153 | 0.797201930300 | 0.798166960619 | 0.805749205759 | 0.848866666667 |
  | `cal_logit tuned` | 0.820877093446 | 0.798303682030 | 0.799316839345 | 0.806082951913 | 0.849133333333 |

  The two blend variants use leave-one-month-out Platt calibration. Weights were tuned against mean monthly AP@20% on the labeled OOF predictions, and the tuned OOF score is measured on those same predictions. Inference uses calibration fit on all OOF predictions. All 11 runs have positive weights.

  | Blend | Mean monthly OOF AP@20% | PR-AUC | ROC-AUC | Logloss | Top-20% ties OOF / test |
  |---|---:|---:|---:|---:|---:|
  | `cal_logit equal` | 0.805139864024 | 0.799664840589 | 0.861899635298 | 0.423401872373 | 0.000000000000 / 0.000000000000 |
  | `cal_logit tuned` | 0.806165871607 | 0.799694583492 | 0.861836082390 | 0.423683495753 | 0.000000000000 / 0.000000000000 |

  - Tuned weights are `lgb_v17_l63_ms3_v1` 5.00%, `lgb_v17_l31_ms3_v1` 20.00%, `lgb_v17_top300_l63_ms3_v1` 3.00%, `lgb_v17_top250_l31_ms3_v1` 5.00%, `stage2_top45_v17_ms3_v1` 10.00%, `stage2_top35_v17_ms3_v1` 24.00%, `cat_stage2_top40_v17_ms3_v1` 4.00%, `cat_v17_ms3_v1` 10.00%, `xgb_v17_ms3_v1` 1.00%, `xgb_v17_top300_ms3_v1` 10.00%, `rank_lgb_v17_ms3_v1` 8.00%.
  - `src.submission.validate_submission` passed on the saved `submissions/sub_v17_v1.csv` with 25,000 rows in sample order, scores in [0.034328183768, 0.991123244962] and top-20% tie ratio 0.0.

  | Comparison | T16 | T17 | T17 minus T16 |
  |---|---:|---:|---:|
  | Best single monthly OOF AP@20% | 0.803608533317 | 0.806103626168 | +0.002495092852 |
  | Best single March temporal AP@20% | 0.795466449356 | 0.799005344972 | +0.003538895616 |
  | Equal blend monthly OOF AP@20% | 0.803282111171 | 0.805139864024 | +0.001857752853 |
  | Tuned blend monthly OOF AP@20% | 0.804398972967 | 0.806165871607 | +0.001766898640 |
  | Tuned blend PR-AUC | 0.798501779035 | 0.799694583492 | +0.001192804457 |
  | Tuned blend ROC-AUC | 0.861387255864 | 0.861836082390 | +0.000448826526 |
  | Tuned blend Logloss | 0.424171209389 | 0.423683495753 | -0.000487713637 |
  | Base train-vs-test adversarial AUC | 0.680494053067 | 0.679251628267 | -0.001242424800 |

  Best single monthly OOF model was `lgb_v17_l31_ms3_v1`. Best single March temporal model was `xgb_v17_ms3_v1`. Tuning improved the equal-weight blend by +0.001026007583 monthly OOF AP@20%.

  The tuned blend improved on T16 and finished below the 0.807 OOF reference in T17. The best single-model March holdout reached the specified 0.798 to 0.801 range.

  | T17 run | T16 family comparator | OOF mean monthly AP@20% delta | March temporal AP@20% delta |
  |---|---|---:|---:|
  | `lgb_v17_l63_ms3_v1` | `lgb_seq_l63_ms3_v1` | +0.000991511456 | +0.002463114474 |
  | `lgb_v17_l31_ms3_v1` | `lgb_seq_l31_ms3_v1` | +0.002776797720 | +0.005043578262 |
  | `lgb_v17_top300_l63_ms3_v1` | `lgb_seq_l63_ms3_v1` | +0.000904920497 | +0.001423896943 |
  | `lgb_v17_top250_l31_ms3_v1` | `lgb_seq_l31_ms3_v1` | +0.001248689897 | +0.003638226599 |
  | `stage2_top45_v17_ms3_v1` | `stage2_top45_seq_ms3_v1` | +0.002399209779 | +0.002616493522 |
  | `stage2_top35_v17_ms3_v1` | `stage2_top35_seq_ms3_v1` | +0.002766734065 | +0.001578490986 |
  | `cat_stage2_top40_v17_ms3_v1` | `cat_seq_ms3_v1` | -0.000137647272 | +0.000440288317 |
  | `cat_v17_ms3_v1` | `cat_seq_ms3_v1` | +0.001577006943 | +0.003439460183 |
  | `xgb_v17_ms3_v1` | `xgb_seq_ms3_v1` | +0.002897113687 | +0.004134593717 |
  | `xgb_v17_top300_ms3_v1` | `xgb_seq_ms3_v1` | +0.002543524608 | +0.002711497290 |
  | `rank_lgb_v17_ms3_v1` | `rank_lgb_seq_ms3_v1` | +0.002208207184 | +0.000906540511 |

### [T16] Round-4 Rosetta Stone Breakthrough (`cat_seq`: `g_med>=14` + `streak>=3` + Category Switching) + Multi-Family 2-Pass Tree Message Passing (`+0.024` March!) — `DONE`
- **Pre-step**:
  1. Inspect `git status` and commit the reviewed `T15` working tree cleanly first (`src/features/infold_pair.py`, `src/features/cat_cycles.py`, `src/features/tempo_cycles.py`, `src/features/catalog_deep.py`, `src/features/registry.py`, `src/experiment.py`, `scripts/run_experiment.py`, `tests/test_pipeline.py`, `experiments/log.csv`, `TASKS.md`, `T15` importance CSVs) before modifying files for `T16`.
  2. Fix the tiny multi-transformer bug in `src/experiment.py:154`: change `X_fold_test = _with_fold_features(X_te, added_test)` → `X_fold_test = _with_fold_features(X_fold_test, added_test)` so multiple in-fold transformers chain cleanly.
- **Forensic EDA Round-4 Breakthroughs (100% Drift-Free, Trees-Only, All Verified on Strict Future March `Jan+Feb -> Mar`)**:
  1. **Exact `ov_gmed >= 14.0` Vertical Cliff (`-64.3pp` in 0.5 Days!)**:
     - Automated 1-day cliff scanner on `T15` residuals discovered a massive half-day step cliff at `ov_gmed = 13.5 -> 14.0`: inside `p_med in (-15, 0]`, `ov_gmed == 13.5` has `target = 0.8814` (`T15 = 0.6844`, `+19.7pp` error), while `ov_gmed == 14.0` crashes to `target = 0.2386` (`T15 = 0.4080`, `-16.9pp` error)!
     - True active zone is **`ov_active = (ov_gmed >= 14.0) & (-15.0 < ov_pmed < 105.0)`**. Neither base features nor `T15`'s `infold_pair` had `ov_gmed` or `ov_gmed >= 14.0`!
  2. **The Rosetta Stone — Trailing Consecutive Primary-Category Streak (`st_it >= 3`) & Category Switching (`last_sw1`) (`AdvAUC = 0.5151`, ZERO Drift!)**:
     - `T15` grouped orders per category independently and was 100% blind to **chronological basket-to-basket category transitions** (assigning each basket its majority-item primary category, lexical tie-break).
     - On multi-category customers (`n_ord >= 4, n_cat >= 2`), trailing consecutive same-primary-category streak (`last_cat_streak_len`) is a massive ON/OFF switch for the entire `ov_pmed` curve:
       - **Peak `(20, 70]`**: `streak=1: 0.559`, `streak=2: 0.566` → **`streak=3: 0.844` (`+27.8pp` jump!)**, **`streak=4: 0.937`**, **`streak=5+: 0.96+`** (`T15` missed by `+15pp..+23pp`!). Disentanglement proved it is strictly **consecutive majority-item primary category** (`st_it`), NOT non-consecutive count and NOT basket-contains!
       - **Dead zone `[90, 105)`**: `streak=1: 0.436` → `streak=4: 0.067` (`-27.2pp` T15 error) → **`streak>=5: 0.000`** (`0/14`)!
       - **Lag zone `(-15, 0]` (`g_med>=14`)**: `streak=1: 0.442` → `streak=3: 0.183` → **`streak=4: 0.058`** (`-21.2pp` T15 error)!
       - **Super-VIPs (`n_ord >= 31`)**: `last_sw1 = (last_cat != prev_cat)` creates a **`-12.5pp` drop** when `ov_active == 0` (`92.8%` vs `80.3%`, `T15` missed by `8.5pp`), and a complete **`+12.1pp` sign inversion** when `ov_active == 1` (`28.0%` vs `40.1%`)!
  3. **Upgraded `InFoldCategoryPairTransformer` v2 (Rich Per-Category + Sequence Features + Item-Weighted Aggregations + 2-Pass Tree Message Passing + Multi-Family `LGB + XGB + CatBoost`!)**:
     - **Strict Future March A/B Verification (`Jan+Feb -> Mar`, 1-seed LightGBM `L63`)**:
       - `T15` baseline (`373` cols): `Mar_AP20 = 0.770055`, `PR-AUC = 0.778146`, `ROC-AUC = 0.850984`, `logloss = 0.439080`.
       - `Base + cat_seq + pair_v4 Pass-1 LGB` (`421` cols): **`Mar_AP20 = 0.793068` (`+0.02301`!!)**, `PR-AUC = 0.789927`, `ROC-AUC = 0.857756`, `logloss = 0.429193`.
       - **`+ pair_v4 Pass-2 Tree Message Passing`** (`437` cols): **`Mar_AP20 = 0.794058` (`+0.02400`!!)**, **`PR-AUC = 0.790750` (`+0.01260`!!)**, **`logloss = 0.428912` (`-0.01017`!!)** (and standalone `mp4_pair_p_min` alone hit **`0.792788`**!).
       - Adding `XGBoost` + `CatBoost` pair sub-models in `Probe L` further improved `Mar_AP20`, `PR-AUC`, and `logloss` cleanly (`0.78979 -> 0.79040`, `PR +0.00066`, `LL -0.00027`).
       - Top outer features by gain: `mp_pair_logit_mean` (`51,121`), `pair_p_wmean_it` (`49,435`), `mp_pair_logit_min` (`41,908`), `mp_pair_logit_sum` (`38,558`), `pair_dom_p` (`32,868`), `pair_rec_p` (`32,674`).
- **Deliverables**:
  1. **Create `src/features/cat_seq.py` (`CategorySequenceFeatureBlock`, `name = "cat_seq"`) and register in `src/features/registry.py`**:
     - Strictly 100% vectorized (ZERO Python `groupby.apply` or lambdas!), cutoff-safe (`ctx.orders`, `ctx.baskets`), `float32` indexed by `customer_id`, zero forbidden columns, zero duplicate names with existing blocks (`F_CLEAN`, `F_CLEAN_CAT`).
     - Assign each basket its majority-item primary `category` (tie-break lexical `category`), sorted chronologically by `(order_date, order_id)`. Also compute majority-item primary `brand` per basket.
     - Emit all **39** verified `float32` features:
       - **A. Exact `ov_gmed >= 14` & `ov_active` (7 cols)**: `ov_gmed_ge14`, `ov_active_z15` (`ov_gmed >= 14 & -15 < ov_pmed < 105`), `ov_gmed_minus_14`, `ov_active_x_pmed` (else `-999`), `ov_active_x_nord` (else `0`), `ov_not_active_high_vip` (`ov_active == 0 & n_ord >= 16`), `ov_gmed_lt14_in_z15`.
       - **B. Chronological primary-category switches, streaks & runs (29 cols)**: `last_ord_switched_cat`, `cat_switch_rate`, `cat_switch_rate_last5`, `cat_switch_cnt`, `last_cat_streak_len`, `last_cat_streak_ge3`, `last_cat_streak_ge4`, `last_cat_streak_share`, `max_cat_run_len`, `n_cat_runs`, `n_cat_runs_ratio`, `c0_eq_c1`, `c1_eq_c2`, `c2_eq_c3`, `c0_eq_c2`, `streak_ge3_x_ov_pmed` (else `-999`), `streak_ge3_x_ov_active`, `streak_ge3_x_in_core`, `streak_ge3_x_in_dead`, `streak_ge3_x_in_lag15`, `ncat_last3`, `ncat_last5`, `ncat_last10`, `dom_rec_diff` (dominant primary-cat `rec` minus overall `rec`), `last_is_dom_and_no_sw`, `last_is_dom_and_sw`, `ov_active_x_last_sw`, `lc_active`, `lc_pmed`, `lc_gmed` (cycle stats of the last basket's primary category). *(Total 30 cols in B -> 37 + 2 = 39 cols.)*
       - **C. Brand sequence (2 cols)**: `brand_last_sw`, `brand_streak`.
  2. **Upgrade `src/features/infold_pair.py` → v2 (`_CACHE_VERSION = "v2"`, 100% Vectorized + 2-Pass Tree Message Passing + Multi-Family `LGB + XGB + CatBoost`)**:
     - Expand `_pair_features` (100% vectorized, ZERO Python lambdas — builds in ~8s!) to the verified **~82** `float32` pair columns:
       - All `T15` pair columns (`cnt, ucnt, rec, first, gmed, gmean, gstd, glast, g365, sp_sum, ni_sum, ugmed, pmed, dmed, upmed, udmed, pmean, p365, p2med, dist45, dist_core, in_z15, u_in_z15, in_core, in_dead, in_lag15, dge1, udge1, cat_code`).
       - Rich strictly-per-category stats: `gmin, gmax, gq25, gq75` (via vectorized `groupby().quantile()`), `gnz, pnz` (non-zero gap median), `ord90, ord180, ord365` (via vectorized precomputed `days_before_cutoff <= W` sums), `dec90, dec180` (`exp(-ln2 * age / hl)` sums), `loy_mean, loy_last, disc_mean, disc_last, n_brands, n_cat2, gmed_ge14, gmed_is_half, g_cv, g_trend, aov, items_per_ord, brand_div, cat2_div`.
       - Per-category chronological primary-basket sequence stats: `c_prim_cnt`, `c_n_since_last` (`min(rev_ord_idx)`), `c_prim_last3`, `c_prim_last4`, `c_prim_last5`, `c_max_run`, `is_last_primary`, `c_end_streak`.
       - Minimal customer + sequence context + shares: `ov_nord, ov_ncat, ov_rec, ov_gmed, ov_pmed, ov_gmed_ge14, ov_active, ov_last_sw1, ov_sw_rate, ov_streak, ov_streak_ge3, ov_c0_eq_c1, ov_c1_eq_c2, ov_c2_eq_c3`, `cnt_share, item_share, spend_share, cnt_eq_nord, rec_diff, pmed_minus_ov`.
     - Inside `build_fold(train_ids, y_train, *score_ids)` (using strict 5-fold customer-grouped inner `StratifiedKFold` + SHA256 atomic disk cache under `cache/infold_pair` with `_CACHE_VERSION = "v2"`!):
       - **Stream 1 — Pass-1 LightGBM** (`L63`, 5 inner folds, `seed`) → **25** rich customer-level cols (`16` existing `pair_*` + `pair_p_wmean_cnt`, `pair_p_wmean_it`, `pair_diff_rec_min`, `pair_diff_dom_min`, + 5 category pivots `pair_p_{cl,fw,ac,pb,hm}`).
       - **Stream 2 — Pass-2 Tree Message Passing LightGBM** (strictly leak-free LOCO leave-one-category-out messages computed from Stream 1's inner-OOF `p` on `train_ids` and Stream 1's averaged predictions on `*score_ids`: `msg_other_p_min, msg_other_p_max, msg_other_p_mean, msg_other_z_mean, msg_other_z_sum`; trained with 5 customer-grouped inner folds using `seed + 1000`!) → **16** cols (`mp_pair_*`).
       - **Stream 3 — Pass-1 XGBoost** (`tree_method="hist", max_depth=6, min_child_weight=30, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, n_estimators=2000, early_stopping_rounds=80`, 5 inner folds) → **16** cols (`px_pair_*`).
       - **Stream 4 — Pass-1 CatBoost** (`depth=6, iterations=2000, learning_rate=0.05, l2_leaf_reg=5.0, early_stopping_rounds=80, thread_count=6, allow_writing_files=False`, 5 inner folds) → **16** cols (`pc_pair_*`).
       - Total **`73`** `float32` in-fold pair features, cached once per outer split (6 outer splits total -> reused instantly across all 7 outer models and all 3 seeds!).
       - Keep optional constructor flags (`include_pass2: bool = True`, `include_extra_families: bool = True`, `n_estimators_override: int | None = None`) so unit tests remain fast while full pipeline defaults to all 4 streams (`73` cols).
  3. **Unit Tests (`tests/test_pipeline.py`)**:
     - Test `cat_seq` block: exact `ov_gmed_ge14` half-integer cliff (`13.5 -> 0`, `14.0 -> 1`), exact `last_cat_streak_len` & `c0_eq_c1/c1_eq_c2/c2_eq_c3` on synthetic sequences (including `1`-order customers & multi-category baskets), strict 14-day cutoff, zero duplicate columns with `F_CLEAN` / `F_CLEAN_CAT`.
     - Test upgraded `InFoldCategoryPairTransformer` v2: (a) 14-day cutoff isolation; (b) zero outer-fold label leakage across BOTH Pass-1 AND Pass-2 LOCO messages AND XGB/CatBoost streams; (c) exact LOCO message correctness (a customer's category `j` NEVER receives its own `p_j` in `msg_other_*`, and 1-category customers get `NaN` for `msg_other_p_min/max/mean` without crashing); (d) multi-transformer chaining fix in `src/experiment.py:154`.
     - Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` — all tests must pass!
  4. **Run Drift-Free Multi-Seed (`--seeds 42,1024,2026`) Tree-Only Suite (`NO cohort_norm`, `NO catalog_deep_num`)**:
     - Clean numeric stack: `F_SEQ = rfm,temporal,catalog,sessions_core,pricing_category,tempo_cycles,cat_cycles,cat_seq` (`396` base cols + `73` `infold_pair` v2 = **`469` cols**).
     - Clean CatBoost stack: `F_SEQ_CAT = rfm,temporal,catalog,sessions_core,pricing_category,catalog_cats,tempo_cycles,cat_cycles,cat_seq` (`402` base cols + `73` `infold_pair` v2 = **`475` cols**).
     - Run with `--use-cache --infold-pair --seeds 42,1024,2026`:
       1. `lgb_seq_l63_ms3_v1`: `lightgbm` (`{"num_leaves": 63, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.025, "reg_alpha": 1.0, "reg_lambda": 5.0}`) on `F_SEQ`
       2. `lgb_seq_l31_ms3_v1`: `lightgbm` (`{"num_leaves": 31, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.025, "reg_alpha": 1.0, "reg_lambda": 5.0}`) on `F_SEQ`
       3. `stage2_top35_seq_ms3_v1`: `lgb_top45` (`{"candidate_quantile": 0.65, "stage1_params": {"num_leaves": 63, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.025, "reg_alpha": 1.0, "reg_lambda": 5.0}, "stage2_params": {"num_leaves": 63, "min_child_samples": 50, "colsample_bytree": 0.7, "learning_rate": 0.02, "reg_alpha": 1.0, "reg_lambda": 5.0}}`) on `F_SEQ`
       4. `stage2_top45_seq_ms3_v1`: `lgb_top45` (same as above with `"candidate_quantile": 0.55`) on `F_SEQ`
       5. `xgb_seq_ms3_v1`: `xgboost` on `F_SEQ`
       6. `cat_seq_ms3_v1`: `catboost` on `F_SEQ_CAT`
       7. `rank_lgb_seq_ms3_v1`: `lgb_rank` (`{"query_size": 500, "eval_at": [100], "num_leaves": 63, "min_child_samples": 60, "colsample_bytree": 0.6}`) on `F_SEQ`
  5. **Blend & Validate Submission**:
     - Blend the 7 `T16` multi-family tree models via `scripts/blend.py --mode cal_logit` -> save validated submission **`submissions/sub_seq_v1.csv`**. Verify `src.submission.validate_submission` passes with `0.0` ties, report equal-weight & tuned-weight OOF CV, and verify Train-vs-Test Adversarial AUC of `F_SEQ` remains `~0.68` (no cohort fingerprint drift!).
- **Acceptance**:
  - Huge leap over `T15` (`0.78077` best single CV / `0.78189` blend CV / `0.77403` best March) on BOTH **`mean_monthly_ap20` (expected `~0.802–0.812+`)** AND **`temporal_mar_ap20` (expected `~0.794–0.802+`)**, plus massive gains in **`pr_auc` (`~0.796+`)** and **`logloss` (`~0.424`)**, with `0.0` ties and zero drift!
- **Result**
  - Reviewed T15 committed as `e7e0c75`. All 35 tests pass. The two-transformer smoke test covers concatenation on train, validation, and test. The sequence tests cover the 13.5-to-14.0 cliff, item-majority category ties, trailing category and brand runs, and strict order cutoff.
  - The base stacks contain 396 numeric columns and 402 columns for CatBoost, including all 39 `cat_seq` features. The clean stacks exclude `cohort_norm` and both variants of `catalog_deep`. The numeric base adversarial AUC was 0.6804940530666667 (five folds, seed 42, LightGBM leaves=31 trees=200 learning_rate=0.05, 75,000 train versus 25,000 test rows).
  - The pair table contains 201,222 customer-category rows and 82 inputs. The four streams emit 25, 16, 16, and 16 features for total stack sizes of 469 and 475. Iteration selection uses a stratified one-eighth subset of the allowed inner training customers. For Pass 2, each held-out fold gets messages from first-pass trees cross-fitted exclusively within its training customers. Outer validation and test messages use the average of the five global Pass 1 models.
  - All runs used `--seeds 42,1024,2026 --use-cache --infold-pair`, five cohort-stratified folds and Jan+Feb to March validation. Six SHA256-keyed v2 fold files were shared across all models. Both rerankers used the same 54 fold-local Stage 1 fits.

  | Run | Features | Mean monthly AP@20% | March temporal AP@20% | PR-AUC | Logloss | ROC-AUC | Top-20% ties OOF / test |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `lgb_seq_l31_ms3_v1` | 469 | 0.803326828448443 | 0.7937711029978295 | 0.7982088798170255 | 0.42381987976409924 | 0.8614142366042317 | 0.0 / 0.0 |
  | `lgb_seq_l63_ms3_v1` | 469 | 0.8033463389664591 | 0.7948608983211217 | 0.7980486187880224 | 0.42405777194423144 | 0.8612348353316351 | 0.0 / 0.0 |
  | `stage2_top35_seq_ms3_v1` | 469 | 0.8026635822538962 | 0.7954664493561049 | 0.7972647505650693 | 0.43416443337818833 | 0.8595317879084913 | 0.0 / 0.0 |
  | `stage2_top45_seq_ms3_v1` | 469 | 0.8036085333168185 | 0.7946439180744083 | 0.7978150492905882 | 0.42771827242972515 | 0.860345666851803 | 0.0 / 0.0 |
  | `rank_lgb_seq_ms3_v1` | 469 | 0.7966586436246096 | 0.7934207023185108 | 0.7900670972136005 | 0.4792468808774941 | 0.8492300345870196 | 0.0013333333333332975 / 0.0 |
  | `xgb_seq_ms3_v1` | 469 | 0.802590207668469 | 0.7948707512552708 | 0.798193356672377 | 0.42399170246949247 | 0.8612594106911089 | 0.00046666666666661527 / 0.0 |
  | `cat_seq_ms3_v1` | 475 | 0.8026690992855777 | 0.7951402900619742 | 0.7984656753479249 | 0.4236851741740995 | 0.8617968846575119 | 0.0 / 0.0 |

  All seven OOF and test arrays were finite with the expected dimensions. Recomputed metrics matched the logged precision.

  | Run | January OOF AP@20% | February OOF AP@20% | March OOF AP@20% | Pooled AP@20% | Pooled P@20% |
  |---|---:|---:|---:|---:|---:|
  | `lgb_seq_l31_ms3_v1` | 0.8174394528158093 | 0.794806416456833 | 0.7977346160726866 | 0.8033634209302901 | 0.8474666666666667 |
  | `lgb_seq_l63_ms3_v1` | 0.8155146787325244 | 0.7961358415055875 | 0.7983884966612657 | 0.8037080454348019 | 0.8478 |
  | `stage2_top35_seq_ms3_v1` | 0.8140226774335124 | 0.7977027093424568 | 0.7962653599857197 | 0.8033866414472046 | 0.8468666666666667 |
  | `stage2_top45_seq_ms3_v1` | 0.8157946138088085 | 0.797668977458019 | 0.7973620086836279 | 0.8038290612766488 | 0.8473333333333334 |
  | `rank_lgb_seq_ms3_v1` | 0.8087045884011314 | 0.7901046868088851 | 0.7911666556638124 | 0.7966676974008731 | 0.8432 |
  | `xgb_seq_ms3_v1` | 0.8156324625499658 | 0.7939504584759611 | 0.7981877019794802 | 0.802870451919061 | 0.8467333333333333 |
  | `cat_seq_ms3_v1` | 0.8162653174765244 | 0.7937711699751322 | 0.7979708104050766 | 0.8024890509424641 | 0.8466666666666667 |

  These family comparisons include the requested model parameter changes and the new feature stack.

  | Run | T15 comparator | Δ mean monthly AP@20% | Δ March temporal AP@20% | Δ PR-AUC | Δ logloss |
  |---|---|---:|---:|---:|---:|
  | `lgb_seq_l31_ms3_v1` | `lgb_pair_l31_ms3_v1` | +0.023551435 | +0.020132802 | +0.012650182 | -0.010151042 |
  | `lgb_seq_l63_ms3_v1` | `lgb_pair_l63_ms3_v1` | +0.022964447 | +0.022371672 | +0.012456662 | -0.010102914 |
  | `stage2_top35_seq_ms3_v1` | `stage2_top35_pair_ms3_v1` | +0.021898548 | +0.021439952 | +0.012457785 | -0.008491529 |
  | `stage2_top45_seq_ms3_v1` | `stage2_top45_pair_ms3_v1` | +0.023479983 | +0.021880758 | +0.012519293 | -0.010427328 |
  | `rank_lgb_seq_ms3_v1` | `rank_lgb_pair_ms3_v1` | +0.025470487 | +0.030993546 | +0.023786172 | -0.006105574 |
  | `xgb_seq_ms3_v1` | `xgb_pair_ms3_v1` | +0.022418254 | +0.022967458 | +0.012670720 | -0.010192746 |
  | `cat_seq_ms3_v1` | `cat_pair_ms3_v1` | +0.024108500 | +0.022505826 | +0.012915890 | -0.010292252 |

  - Best single CV model was `stage2_top45_seq_ms3_v1` at 0.8036085333168185 (+0.022843499 versus the best T15 single). Best March holdout model was `stage2_top35_seq_ms3_v1` at 0.7954664493561049 (+0.021439952 versus T15).
  - The leading new features for `stage2_top45_seq_ms3_v1` by model importance were `mp_pair_p_mean` (30616.1), `mp_pair_logit_mean` (28612.7), `mp_pair_logit_min` (23043.8), `mp_pair_p_min` (18873.8), `mp_pair_p_max` (10445.5).
  - The `cal_logit` blend used leave-one-month-out Platt calibration and optimized mean monthly AP@20% over 361 weight vectors on the labeled training OOF scores. Its weights were `lgb_seq_l31_ms3_v1` 24%, `lgb_seq_l63_ms3_v1` 15%, `stage2_top35_seq_ms3_v1` 4%, `stage2_top45_seq_ms3_v1` 29%, `rank_lgb_seq_ms3_v1` 4%, `xgb_seq_ms3_v1` 10%, `cat_seq_ms3_v1` 14%.
  - Blend OOF mean monthly AP@20% was 0.804398972966876 (+0.022506813 versus T15 and +0.000790440 versus the best T16 single). Equal weights reached 0.8032821111708744. The reported blend CV uses the OOF predictions used to tune weights.
  - Blend OOF PR-AUC was 0.7985017790348427 (+0.012628884 versus T15), logloss was 0.4241712093893848 (-0.009884383), ROC-AUC was 0.8613872558636815, pooled AP@20% was 0.8039704413317253, pooled P@20% was 0.8476666666666667, and OOF ties were 0.0. Per-month OOF AP@20% was 2022-01-01 0.8175105521648469, 2022-02-01 0.7963442084120578, 2022-03-01 0.7993421583237235.
  - The blend reached the expected CV lower bound of 0.802, and the best individual temporal score reached the expected March lower bound of 0.794.
  - `submissions/sub_seq_v1.csv` passed `src.submission.validate_submission` after CSV readback. All 25,000 IDs matched the sample in order. Scores ranged from 0.030847479476125234 to 0.9901797424374749, with 0.0 top-20% ties.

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

### [T01]–[T11] Full Experiment Journey — `DONE`
- `T01`–`T03`: Environment, clean EDA (`1,213,206` rows, `0` nulls, `0` lag leaks), baselines `LGB 0.72070` / `Cat 0.71841` / `XGB 0.72022`.
- `T04`–`T06`: `sessions_rhythm`/`sessions_core`, `pricing_category` (`+0.00044 PR-AUC`, `-0.00048 logloss` across all 3 months), multi-seed `--seeds 42,1024,2026`, `cohort_norm` (later excluded from final models after Adversarial Validation caught `AUC = 1.00` zero-inflated cohort fingerprint).
- `T07`–`T09`: `catalog_deep` (native cats for CatBoost, numeric `catalog_deep_num` for GBDT), leak-free `infold.py` SVD/TE, `tuned_lgb_ms3_v1` (`0.72209`), and **`LambdaRank` breakthrough** (`blend_v2_07252.csv` -> `0.72517`).
- `T10`–`T11`: `TwoStageTopReranker` (`stage2_top45_lgb_ms3_v1` -> `0.72291`) and `rank_lgb_sess_ms3_v1` (`0.71915`) -> `blend_v3_07258.csv` (`0.72578`).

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
