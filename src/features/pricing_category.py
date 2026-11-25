"""Category mix, pre-discount pricing, and loyalty features."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.config import DATE_COL, ID_COL
from src.features.base import FeatureContext


# Fixed catalog categories keep the same feature schema when a cohort lacks a category.
CATEGORIES = ("ACCESSORIES", "CLOTHES", "FOOD", "FOOTWEAR", "HOME", "PERFUME & BEAUTY", "TOYS")
CATEGORY_SLUGS = tuple(re.sub(r"[^a-z0-9]+", "_", cat.lower()).strip("_") for cat in CATEGORIES)


class PricingCategoryFeatureBlock:
    name = "pricing_category"

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        orders, baskets = ctx.orders, ctx.baskets
        customers = pd.Index(ctx.targets[ID_COL].unique(), name=ID_COL)
        item_groups = orders.groupby(ID_COL, sort=False)
        basket_groups = baskets.groupby(ID_COL, sort=False)

        category_stats = orders.groupby([ID_COL, "category"], sort=False, observed=True)[
            "days_before_cutoff"
        ].agg(item_count="size", recency="min")
        counts = category_stats["item_count"].unstack().reindex(index=customers, columns=CATEGORIES)
        n_items = item_groups.size().reindex(customers, fill_value=0)
        shares = counts.fillna(0).div(n_items.clip(lower=1), axis=0)
        category_recency = category_stats["recency"].unstack().reindex(
            index=customers, columns=CATEGORIES
        )
        feats = shares.set_axis([f"cat_item_share_{slug}" for slug in CATEGORY_SLUGS], axis=1).join(
            category_recency.set_axis([f"cat_recency_{slug}" for slug in CATEGORY_SLUGS], axis=1)
        )

        discount = orders["discount_percent"]
        full_price = orders["paid_price"] / (1.0 - discount / 100.0).clip(lower=0.05, upper=1.0)
        full_price_groups = full_price.groupby(orders[ID_COL], sort=False)
        feats["mean_full_price"] = full_price_groups.mean()
        feats["effective_discount_rate"] = 1.0 - item_groups["paid_price"].sum(min_count=1) / (
            full_price_groups.sum(min_count=1) + 1e-5
        )

        # The registry supplies cutoff-filtered items. The median is local to the exact scoring cohort.
        cat2_median = orders.groupby([DATE_COL, "category2"], sort=False, observed=True)[
            "paid_price"
        ].transform("median")
        relative_price = orders["paid_price"] / (cat2_median + 1e-3)
        relative_price_groups = relative_price.groupby(orders[ID_COL], sort=False)
        feats["rel_price_cat2_mean"] = relative_price_groups.mean()
        feats["rel_price_cat2_std"] = relative_price_groups.std()
        # Baskets are sorted chronologically, with order ID breaking same-date ties.
        last_order_id = basket_groups["order_id"].last()
        last_order = orders["order_id"].eq(orders[ID_COL].map(last_order_id))
        feats["rel_price_cat2_last_order"] = relative_price[last_order].groupby(
            orders.loc[last_order, ID_COL], sort=False
        ).mean()

        loyalty = baskets["basket_mean_loyalty"]
        basket_age = baskets["days_before_cutoff"]
        item_age = orders["days_before_cutoff"]
        loyalty_by_window = {
            window: loyalty.where(basket_age.le(window)).groupby(baskets[ID_COL], sort=False).mean()
            for window in (90, 365)
        }
        discount_by_window = {
            window: discount.where(item_age.le(window)).groupby(orders[ID_COL], sort=False).mean()
            for window in (90, 365)
        }
        feats["loyalty_mean_90d"] = loyalty_by_window[90]
        feats["loyalty_trend_90_365"] = loyalty_by_window[90] - loyalty_by_window[365]
        feats["loyalty_ge15_order_share"] = loyalty.ge(15).groupby(baskets[ID_COL], sort=False).mean()
        feats["days_since_last_loyalty_order"] = (
            basket_age.where(loyalty.gt(0)).groupby(baskets[ID_COL], sort=False).min()
        )
        feats["heavy_discount_share_30"] = discount.ge(30).groupby(orders[ID_COL], sort=False).mean()
        feats["discount_mean_90d"] = discount_by_window[90]
        feats["discount_trend_90_365"] = discount_by_window[90] - discount_by_window[365]

        basket_columns = ["basket_price", "basket_items"]
        all_orders_mean = basket_groups[basket_columns].mean()
        last3 = basket_groups.tail(3).groupby(ID_COL, sort=False)[basket_columns].mean()
        basket_ratios = last3.div(all_orders_mean.where(all_orders_mean.ne(0))).rename(
            columns={"basket_price": "aov_last3_over_all", "basket_items": "items_last3_over_all"}
        )
        return feats.join(basket_ratios).astype(np.float32)
