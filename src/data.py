"""Data loading and anti-leakage temporal filtering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATE_COL, ID_COL, LAG_DAYS, PATHS, PipelinePaths


@dataclass
class RawDataset:
    train: pd.DataFrame
    test: pd.DataFrame
    sample_submission: pd.DataFrame
    orders: pd.DataFrame
    products: pd.DataFrame


def _read_parquet_safe(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except ImportError as exc:
        raise ImportError(
            f"Cannot read {path.name}: install pyarrow (`pip install pyarrow`) "
            "or run `pip install -r requirements.txt`."
        ) from exc


def load_raw_data(paths: PipelinePaths = PATHS) -> RawDataset:
    """Load all raw competition files with normalized datetime columns."""
    train = pd.read_csv(paths.train_csv)
    test = pd.read_csv(paths.test_csv)
    sample_sub = pd.read_csv(paths.sample_submission_csv)
    orders = _read_parquet_safe(paths.orders_parquet)
    products = _read_parquet_safe(paths.products_parquet)

    train[DATE_COL] = pd.to_datetime(train[DATE_COL])
    test[DATE_COL] = pd.to_datetime(test[DATE_COL])
    orders["order_date"] = pd.to_datetime(orders["order_date"])

    return RawDataset(
        train=train,
        test=test,
        sample_submission=sample_sub,
        orders=orders,
        products=products,
    )


def prepare_customer_orders(
    targets_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    products_df: pd.DataFrame | None = None,
    lag_days: int = LAG_DAYS,
    max_days_before_scoring: int | None = None,
    raise_on_future_leak: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join orders to (customer_id, scoring_date) and enforce temporal cutoff.

    Guarantees that every returned row satisfies:
        order_date <= scoring_date - lag_days

    Adds helper time columns:
        - cutoff_date: scoring_date - lag_days
        - days_before_cutoff: (cutoff_date - order_date).dt.days  (>= 0)
        - days_before_scoring: (scoring_date - order_date).dt.days (>= lag_days)
    """
    base = targets_df[[ID_COL, DATE_COL]].copy()
    base[DATE_COL] = pd.to_datetime(base[DATE_COL])

    if base[ID_COL].duplicated().any():
        # Supports future extensions if a customer ever appears on multiple dates
        base = base.drop_duplicates([ID_COL, DATE_COL])

    merged = orders_df.merge(base, on=ID_COL, how="inner")
    merged["order_date"] = pd.to_datetime(merged["order_date"])
    merged["cutoff_date"] = merged[DATE_COL] - pd.Timedelta(days=lag_days)
    merged["days_before_cutoff"] = (
        merged["cutoff_date"] - merged["order_date"]
    ).dt.days
    merged["days_before_scoring"] = (
        merged[DATE_COL] - merged["order_date"]
    ).dt.days

    future_mask = merged["days_before_cutoff"] < 0
    n_future = int(future_mask.sum())
    if n_future > 0 and raise_on_future_leak:
        raise ValueError(
            f"Detected {n_future} order rows after cutoff_date "
            f"(order_date > scoring_date - {lag_days}d)!"
        )

    valid_mask = ~future_mask
    n_too_old = 0
    if max_days_before_scoring is not None:
        too_old_mask = merged["days_before_scoring"] > max_days_before_scoring
        n_too_old = int((valid_mask & too_old_mask).sum())
        valid_mask = valid_mask & (~too_old_mask)

    filtered = merged.loc[valid_mask].copy()

    if products_df is not None:
        filtered = filtered.merge(products_df, on="product_id", how="left")

    audit = {
        "rows_before_filter": int(len(merged)),
        "rows_dropped_future_leak": n_future,
        "rows_dropped_too_old": n_too_old,
        "rows_kept": int(len(filtered)),
        "customers_in_targets": int(base[ID_COL].nunique()),
        "customers_with_valid_orders": int(filtered[ID_COL].nunique()),
        "min_days_before_scoring": (
            int(filtered["days_before_scoring"].min()) if len(filtered) else None
        ),
        "max_days_before_scoring": (
            int(filtered["days_before_scoring"].max()) if len(filtered) else None
        ),
    }
    return filtered, audit
