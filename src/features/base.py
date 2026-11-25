"""Base abstractions and shared order-basket aggregation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from src.config import DATE_COL, ID_COL


@dataclass
class FeatureContext:
    """Precomputed leakage-safe tables shared across feature blocks."""

    targets: pd.DataFrame
    orders: pd.DataFrame  # item-level, strictly order_date <= scoring_date - 14d
    baskets: pd.DataFrame  # order-level aggregation of `orders`
    products: pd.DataFrame


class FeatureBlock(Protocol):
    name: str

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        """Return DataFrame indexed by customer_id with engineered features."""
        ...


def build_order_baskets(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse item-level orders into one row per (customer_id, order_id)."""
    if len(orders_df) == 0:
        return pd.DataFrame(
            columns=[
                ID_COL,
                "order_id",
                DATE_COL,
                "order_date",
                "cutoff_date",
                "days_before_cutoff",
                "days_before_scoring",
                "basket_price",
                "basket_items",
                "basket_unique_products",
                "basket_mean_item_price",
                "basket_max_item_price",
                "basket_mean_discount",
                "basket_max_discount",
                "basket_mean_loyalty",
                "basket_max_loyalty",
            ]
        )

    baskets = (
        orders_df.groupby([ID_COL, "order_id"], sort=False, as_index=False)
        .agg(
            scoring_date=(DATE_COL, "first"),
            order_date=("order_date", "first"),
            cutoff_date=("cutoff_date", "first"),
            days_before_cutoff=("days_before_cutoff", "first"),
            days_before_scoring=("days_before_scoring", "first"),
            basket_price=("paid_price", "sum"),
            basket_items=("product_id", "count"),
            basket_unique_products=("product_id", "nunique"),
            basket_mean_item_price=("paid_price", "mean"),
            basket_max_item_price=("paid_price", "max"),
            basket_mean_discount=("discount_percent", "mean"),
            basket_max_discount=("discount_percent", "max"),
            basket_mean_loyalty=("loyalty_percent", "mean"),
            basket_max_loyalty=("loyalty_percent", "max"),
        )
        .sort_values([ID_COL, "order_date", "order_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    return baskets
