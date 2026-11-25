# ROADMAP.md — Lamoda HSE Repeat Purchase 2026

Prioritized engineering roadmap designed for iterative execution with Codex.
Goal: maximize **AP@20%** on `2022-04-01` (`N=25,000`, `K=5,000`) while preserving strong temporal generalization.

---

## Phase 0 — Environment, EDA & Leakage Audit (Do First)
- [ ] Create `.venv` and install dependencies (`pip install -r requirements.txt`).
- [ ] Run `python scripts/eda.py` and inspect `experiments/eda_summary.json`:
  - Verify whether `orders.parquet` already enforces the 14-day lag (`rows_dropped_future_leak == 0`) or contains post-cutoff rows.
  - Check `discount_percent` and `loyalty_percent` scales (`0..1` vs `0..100`), nulls, and outliers.
  - Check for returns / negative or zero `paid_price` rows (returns are crucial in fashion e-commerce!).
  - Check exact date span per cohort (`2022-01-01`, `2022-02-01`, `2022-03-01`, `2022-04-01`) to detect any macro shift in Feb/Mar 2022.
  - Inspect `products.parquet` missingness and cardinalities (`brand`, `category`, `category2`, `gender_product`).

## Phase 1 — End-to-End Baselines & Pipeline Verification
- [ ] Run fast baseline (`histgbdt` or `lightgbm`) on `rfm` only -> record `mean_monthly_ap20` & `temporal_mar_ap20`.
- [ ] Run `lightgbm` on `rfm,temporal,catalog` -> generate first validated submission (`submissions/baseline_lgb.csv`) and verify upload on Kaggle to confirm CV-to-LB alignment!
- [ ] Run baseline `catboost` and `xgboost` on the same feature set to establish 3-family anchor scores.

## Phase 2 — High-Leverage Domain Feature Engineering (Fashion / Lamoda)
Test each block incrementally and log A/B deltas in `experiments/log.csv`:

1. **Cohort-Relative Normalization (`cohort_norm`)**:
   - Within each `scoring_date`, compute rank-percentile and z-score of key RFM/decay/loyalty features (`recency_days`, `orders_90d`, `spend_180d`, `decay_orders_hl90`, `last_order_loyalty`).
   - Hypothesis: removes macro/seasonal level drift between Jan/Feb/Mar and April 2022.
2. **Lamoda Loyalty & Price Mechanics (`pricing_loyalty`)**:
   - Reconstruct full pre-discount price (`paid_price / (1 - discount_rate)` — verify scale in EDA first!).
   - Loyalty tier trajectory: `max_loyalty`, `last_loyalty`, `loyalty_90d - loyalty_365d`, `orders_with_loyalty_increase`.
   - Price tier affinity: customer's mean `paid_price` relative to the average price of the `category2` they buy (budget vs premium buyer within category!).
   - Discount hunter score: correlation between customer's order dates and discount depth; share of orders with `discount > 30%`.
3. **Probabilistic Survival / Buy-Till-You-Die Features (`bgnbd_survival`)**:
   - Exact BG/NBD-inspired / Pareto-NBD-inspired analytical features (`p_alive` proxy, expected purchases in next 90d given `(frequency, recency, T)`).
   - Inter-purchase hazard features: probability under fitted Gamma/Exponential inter-arrival distribution that next order falls in `(14d, 104d]` conditioned on survival up to `recency_days`.
   - Consecutive active-month streak ending at cutoff; max gap vs current silence; trend of gaps (accelerating vs slowing down: linear slope of last 5 gaps).
4. **Assortment Lifecycle & Product Embeddings (`catalog_advanced`)**:
   - **Category repurchase speed** (strictly pre-cutoff!): for each `category` and `category2`, compute median inter-order gap or 90-day repeat rate from historical pre-cutoff orders, then aggregate (mean/max/last-order) per customer. (Cosmetics/kids/basics have much shorter repeat cycles than coats/watches!).
   - **Last-order vs historical similarity**: did the last order introduce a new category/brand or repeat a favorite? Jaccard similarity of `(brand, category2)` between last 90d and older history.
   - **TF-IDF + TruncatedSVD** (16–32 dims) on customer × `brand` and customer × `category2` matrices (both all-time and time-decayed!).
   - **Native categorical top-k features** for CatBoost/LightGBM: `top1_category`, `top1_category2`, `top1_brand`, `last_order_category2`, `last_order_gender`, plus strictly in-fold smoothed target encoding!
5. **Fine-Grained Sequence / Recency-Weighted Features (`sequence_stats`)**:
   - Features of the last 1, 2, 3 orders individually: `days_ago_last1`, `days_ago_last2`, `days_ago_last3`, `price_last1..3`, `items_last1..3`, `loyalty_last1..3`.
   - Ratios `days_ago_last2 - days_ago_last1`, `(days_ago_last1) / (days_ago_last2 - days_ago_last1 + 1)`.
   - Order-hour/day patterns (if date-only: day-of-month payday effects `day <= 5` / `10..15` / `25..31`, day-of-week entropy).

## Phase 3 — AP@20%-Specific Modeling & Objectives
Because only the top 20% (`K = 5,000` of `25,000`) matter:
- [ ] **Early stopping & tuning on `AP@20%`**: evaluate whether early stopping on `ap20` vs `binary_logloss` vs `aucpr` improves OOF `mean_monthly_ap20`.
- [ ] **Learning-to-Rank objectives**:
  - LightGBM `lambdarank` / `rank_xendcg` (mini-queries of 500–2000 customers sampled strictly within the same `scoring_date`).
  - CatBoost `YetiRank` / `QuerySoftMax` / `PairLogitPairwise`.
  - XGBoost `rank:ndcg` / `rank:pairwise`.
- [ ] **Top-focused weighting / Focal / Two-Stage Reranking**:
  - Stage 1: strong global probability model (`oof_p1`).
  - Stage 2: train a dedicated reranker on top 40–50% candidates (highest `oof_p1`) to sharpen discrimination strictly inside the top 20% boundary! (Validate strictly inside CV folds so Stage 1 OOF never leaks into Stage 2!).
- [ ] **Feature Selection**: prune noisy/zero-gain/drifting features using permutation importance on `mean_monthly_ap20` + `temporal_mar_ap20` (and adversarial validation between `train` and `test`!).

## Phase 4 — Model Diversity
Build genuinely distinct model families on the best feature set (all saving `oof/<run>.npy` and `preds/<run>.npy`):
- [ ] **LightGBM** (GBDT + DART or ExtraTrees variant + Ranking variant)
- [ ] **CatBoost** (symmetric oblivious trees with native high-cardinality `brand`/`category2` + text/embedding features)
- [ ] **XGBoost** (depthwise + lossguide)
- [ ] **Tabular Neural Network / Sequence Model (PyTorch on GTX 1650)**:
  - Either MLP/ResNet with quantile/rank-Gauss scaling + brand/category embeddings, OR a compact **GRU/1D-CNN/Transformer over the customer's chronological sequence of orders** `(days_ago, log_price, discount, loyalty, category_emb, brand_emb)`! Sequence models often give massive ensemble gain with GBDTs on transaction histories.
- [ ] **Regularized Linear / Logistic / Calibrated Ridge** on splines + TF-IDF features (fast, low-correlation diversity).

## Phase 5 — Adversarial Validation & Temporal Shift Check
- [ ] Train a classifier to distinguish `2022-04-01` (`test.csv`) from `train.csv` (and `2022-03-01` from `Jan+Feb`).
- [ ] Identify top drifting features (especially important given Spring 2022 seasonality & market shifts) and test dropping or cohort-normalizing them.

## Phase 6 — Ensembling, Post-Processing & Final Selection
- [ ] Compare blending modes (`prob`, `logit`, `rank`, power-rank `p**alpha`) via `scripts/blend.py` and nested CV (optimize weights on 2 months, check on 3rd month, and across 5 folds).
- [ ] Multi-seed averaging for the final top models to reduce top-K ranking variance.
- [ ] Check rank correlation matrix of OOF predictions across ensemble members (target diverse pairs, not 5 nearly-identical LGBMs).
- [ ] Final sanity check on top-20% score distribution, tie ratio (`== 0`), and `validate_submission()` before uploading final 2 selections to Kaggle (1 best CV ensemble + 1 best temporal-holdout/conservative ensemble).
