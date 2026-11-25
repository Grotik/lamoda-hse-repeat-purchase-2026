"""Exploratory Data Analysis & Temporal Leakage Audit for Lamoda HSE 2026."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATE_COL, ID_COL, LAG_DAYS, PATHS, TARGET_COL
from src.data import load_raw_data, prepare_customer_orders


def main() -> None:
    PATHS.ensure_output_dirs()
    ds = load_raw_data(PATHS)

    print("=== 1. SHAPES & KEYS ===")
    print(f"train:             {ds.train.shape} | unique customers: {ds.train[ID_COL].nunique()}")
    print(f"test:              {ds.test.shape} | unique customers: {ds.test[ID_COL].nunique()}")
    print(f"sample_submission: {ds.sample_submission.shape}")
    print(f"orders:            {ds.orders.shape} | unique customers: {ds.orders[ID_COL].nunique()} | unique orders: {ds.orders['order_id'].nunique()}")
    print(f"products:          {ds.products.shape} | unique products: {ds.products['product_id'].nunique()}")

    overlap = len(set(ds.train[ID_COL]) & set(ds.test[ID_COL]))
    print(f"train/test customer overlap: {overlap}")
    print(f"test matches sample_submission order: {(ds.test[ID_COL].values == ds.sample_submission[ID_COL].values).all()}")

    print("\n=== 2. COHORTS & TARGET BALANCE ===")
    cohort_stats = ds.train.groupby(DATE_COL)[TARGET_COL].agg(["count", "sum", "mean"])
    print(cohort_stats)
    print(f"Overall positive rate: {ds.train[TARGET_COL].mean():.5f}")
    print("Test cohorts:", ds.test[DATE_COL].value_counts().sort_index().to_dict())

    print("\n=== 3. ORDERS & PRODUCTS INTEGRITY ===")
    print("Orders nulls:\n", ds.orders.isna().sum())
    print("Products nulls:\n", ds.products.isna().sum())
    print("Orders numeric summary:\n", ds.orders[["paid_price", "loyalty_percent", "discount_percent"]].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))
    print(f"Negative/zero paid_price rows: {(ds.orders['paid_price'] <= 0).sum()}")
    print(f"Orders with missing product_id in products: {(~ds.orders['product_id'].isin(ds.products['product_id'])).sum()}")

    print("\nProducts cardinalities:")
    for col in ["brand", "category", "category2", "gender_product"]:
        print(f"  {col:16s}: nunique={ds.products[col].nunique(dropna=True)}, nulls={ds.products[col].isna().sum()}")
        top_vals = ds.products[col].value_counts(dropna=False).head(5).to_dict()
        print(f"    top5: {top_vals}")

    print("\n=== 4. TEMPORAL LAG & CUTOFF AUDIT ===")
    all_targets = pd.concat(
        [ds.train[[ID_COL, DATE_COL]], ds.test[[ID_COL, DATE_COL]]],
        ignore_index=True,
    )
    filtered, audit = prepare_customer_orders(
        all_targets, ds.orders, products_df=None, lag_days=LAG_DAYS
    )
    print(json.dumps(audit, indent=2))

    print("\nPer-cohort order date span (after cutoff check):")
    per_cohort = filtered.groupby(DATE_COL).agg(
        rows=("order_id", "count"),
        customers=(ID_COL, "nunique"),
        min_order_date=("order_date", "min"),
        max_order_date=("order_date", "max"),
        min_days_before_scoring=("days_before_scoring", "min"),
        max_days_before_scoring=("days_before_scoring", "max"),
    )
    print(per_cohort)

    print("\n=== 5. CUSTOMER ACTIVITY SANITY ===")
    cust_orders = filtered.groupby(ID_COL)["order_id"].nunique()
    print("Orders per customer quantiles:", cust_orders.quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.99]).to_dict())
    missing_train_cust = set(ds.train[ID_COL]) - set(filtered[ID_COL])
    missing_test_cust = set(ds.test[ID_COL]) - set(filtered[ID_COL])
    print(f"Customers with 0 valid orders: train={len(missing_train_cust)}, test={len(missing_test_cust)}")

    # Save audit snapshot for Codex reference
    summary = {
        "train_rows": int(len(ds.train)),
        "test_rows": int(len(ds.test)),
        "orders_rows": int(len(ds.orders)),
        "products_rows": int(len(ds.products)),
        "train_test_customer_overlap": int(overlap),
        "positive_rate": float(ds.train[TARGET_COL].mean()),
        "temporal_audit": audit,
        "missing_order_customers": {
            "train": len(missing_train_cust),
            "test": len(missing_test_cust),
        },
        "discount_range": [
            float(ds.orders["discount_percent"].min()),
            float(ds.orders["discount_percent"].max()),
        ],
        "loyalty_range": [
            float(ds.orders["loyalty_percent"].min()),
            float(ds.orders["loyalty_percent"].max()),
        ],
        "paid_price_min": float(ds.orders["paid_price"].min()),
        "paid_price_max": float(ds.orders["paid_price"].max()),
    }
    out_path = PATHS.experiments_dir / "eda_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EDA summary to {out_path}")


if __name__ == "__main__":
    main()
