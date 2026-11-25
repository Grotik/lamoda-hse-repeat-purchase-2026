"""Rank selected customer activity features within each scoring cohort."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATE_COL, ID_COL
from src.features.base import FeatureContext


class CohortNormFeatureBlock:
    name = "cohort_norm"

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        cohort = pd.to_datetime(ctx.targets.set_index(ID_COL)[DATE_COL])
        customers = cohort.index
        baskets = ctx.baskets
        ages = baskets["days_before_cutoff"]
        basket_groups = baskets.groupby(ID_COL, sort=False)
        feats = pd.DataFrame(index=customers)
        feats["recency_days"] = basket_groups["days_before_cutoff"].min()

        # Match the RFM definitions using the shared cutoff-filtered baskets.
        for window in (30, 90, 365):
            recent = baskets.loc[ages.le(window)].groupby(ID_COL, sort=False)
            feats[f"orders_{window}d"] = recent["order_id"].count().reindex(customers, fill_value=0)
            if window in (30, 365):
                feats[f"spend_{window}d"] = recent["basket_price"].sum().reindex(
                    customers, fill_value=0.0
                )

        ages = ages.clip(lower=0).astype(np.float64)
        for half_life in (30, 90, 180):
            weights = np.exp(-(np.log(2.0) / half_life) * ages)
            decayed_orders = weights.groupby(baskets[ID_COL], sort=False).sum()
            feats[f"decay_orders_hl{half_life}"] = decayed_orders.reindex(customers, fill_value=0.0)

        feats["mean_item_price"] = ctx.orders.groupby(ID_COL, sort=False)["paid_price"].mean()
        feats["mean_discount"] = basket_groups["basket_mean_discount"].mean()
        feats["mean_loyalty"] = basket_groups["basket_mean_loyalty"].mean()
        return feats.groupby(cohort, sort=False).rank(pct=True).add_prefix("cohort_rank_").astype(np.float32)
