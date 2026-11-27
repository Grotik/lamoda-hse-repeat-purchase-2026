"""Cohort-local historical catalog statistics and native categorical features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATE_COL, ID_COL
from src.features.base import FeatureContext


def most_frequent_item_value(items: pd.DataFrame, column: str) -> pd.Series:
    """Most frequent nonmissing item value, with lexical ties."""
    counts = (
        items.groupby([ID_COL, items[column].astype("string")], sort=False)
        .size().rename("item_count").reset_index()
    )
    modes = counts.sort_values(["item_count", column], ascending=[False, True])
    return modes.drop_duplicates(ID_COL).set_index(ID_COL)[column]


def last_basket_item_mask(orders: pd.DataFrame, baskets: pd.DataFrame) -> pd.Series:
    """Select items from the final basket in the shared chronological order."""
    last_order_id = baskets.groupby(ID_COL, sort=False)["order_id"].last()
    return orders["order_id"].eq(orders[ID_COL].map(last_order_id))


class CatalogDeepFeatureBlock:
    name = "catalog_deep"
    include_categories = True

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        orders, baskets = ctx.orders, ctx.baskets
        customers = pd.Index(ctx.targets[ID_COL].unique(), name=ID_COL)
        feats = pd.DataFrame(index=customers)

        # A recent basket can be a follow-up, while only older baskets have a full 90-day label window.
        order_dates = pd.to_datetime(baskets["order_date"])
        next_order_date = order_dates.groupby([baskets[DATE_COL], baskets[ID_COL]], sort=False).shift(-1)
        next_gap_days = (next_order_date - order_dates).dt.days
        basket_key = [DATE_COL, ID_COL, "order_id"]
        eligible = baskets["days_before_cutoff"].ge(90)
        labeled = baskets.loc[eligible, basket_key].astype(orders.dtypes[basket_key]).assign(
            next_gap_days=next_gap_days.loc[eligible],
            hist_rep90=next_gap_days.loc[eligible].le(90).astype(np.float64),
        )
        historical = orders[[*basket_key, "category2", "brand"]].merge(
            labeled, on=basket_key, how="inner", validate="many_to_one"
        )
        # Use the same item weighting for the cohort priors and the catalog estimates.
        priors = historical.groupby(DATE_COL, sort=False).agg(
            p0=("hist_rep90", "mean"), g0=("next_gap_days", "median")
        )
        item_p0 = orders[DATE_COL].map(priors["p0"])
        item_g0 = orders[DATE_COL].map(priors["g0"])

        in_last_order = last_basket_item_mask(orders, baskets)
        last_items = orders.loc[in_last_order]
        for key, prefix, strength in (("category2", "cat2", 30.0), ("brand", "brand", 50.0)):
            cohort_key = [DATE_COL, key]
            stats = historical.groupby(cohort_key, sort=False, observed=True).agg(
                repeats=("hist_rep90", "sum"),
                n_items=("hist_rep90", "size"),
                gap_median=("next_gap_days", "median"),
                n_gaps=("next_gap_days", "count"),
            )
            group_priors = priors.reindex(stats.index.get_level_values(DATE_COL)).set_axis(stats.index)
            order_groups = orders.groupby(cohort_key, sort=False, observed=True)
            lookup = np.log1p(order_groups[ID_COL].nunique()).to_frame("pop_log")
            lookup["hist_rep90"] = (stats["repeats"] + strength * group_priors["p0"]) / (
                stats["n_items"] + strength
            )
            # Censored gaps contribute to the repeat denominator, and only observed gaps inform the median.
            lookup["hist_next_gap"] = (
                stats["gap_median"].fillna(0) * stats["n_gaps"] + strength * group_priors["g0"]
            ) / (stats["n_gaps"] + strength)
            if key == "brand":
                lookup["momentum_60d"] = orders["days_before_cutoff"].le(60).groupby(
                    [orders[DATE_COL], orders[key]], sort=False, observed=True
                ).mean()

            item_keys = pd.MultiIndex.from_frame(orders[cohort_key])
            item_features = lookup.reindex(item_keys).set_axis(orders.index)
            item_features["hist_rep90"] = item_features["hist_rep90"].fillna(item_p0)
            item_features["hist_next_gap"] = item_features["hist_next_gap"].fillna(item_g0)
            by_customer = item_features.groupby(orders[ID_COL], sort=False)
            by_last_order = item_features.loc[in_last_order].groupby(last_items[ID_COL], sort=False)
            feats[f"{prefix}_hist_rep90_mean"] = by_customer["hist_rep90"].mean()
            feats[f"{prefix}_hist_rep90_max"] = by_customer["hist_rep90"].max()
            feats[f"{prefix}_hist_rep90_last_order"] = by_last_order["hist_rep90"].mean()
            feats[f"{prefix}_hist_next_gap_mean"] = by_customer["hist_next_gap"].mean()
            feats[f"{prefix}_pop_log_mean"] = by_customer["pop_log"].mean()
            if key == "brand":
                feats["brand_pop_log_last_order"] = by_last_order["pop_log"].mean()
                feats["brand_momentum_60d_mean"] = by_customer["momentum_60d"].mean()
                feats["brand_momentum_60d_last_order"] = by_last_order["momentum_60d"].mean()

        feats = feats.astype(np.float32)
        if self.include_categories:
            for key in ("brand", "category2"):
                feats[f"top1_{key}"] = most_frequent_item_value(orders, key).astype("category")
            for key in ("brand", "category2", "category", "gender_product"):
                feats[f"last_{key}"] = most_frequent_item_value(last_items, key).astype("category")
        return feats


class CatalogDeepNumericFeatureBlock(CatalogDeepFeatureBlock):
    name = "catalog_deep_num"
    include_categories = False


class CatalogCatsFeatureBlock:
    """Native string categories computed only from a customer's own items."""

    name = "catalog_cats"

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        orders = ctx.orders
        last_items = orders.loc[last_basket_item_mask(orders, ctx.baskets)]
        customers = pd.Index(ctx.targets[ID_COL].unique(), name=ID_COL)
        categories = {
            f"top1_{key}": most_frequent_item_value(orders, key).astype("category")
            for key in ("brand", "category", "category2", "gender_product")
        }
        categories.update({
            f"last_{key}": most_frequent_item_value(last_items, key).astype("category")
            for key in ("brand", "category2")
        })
        return pd.DataFrame(categories, index=customers)
