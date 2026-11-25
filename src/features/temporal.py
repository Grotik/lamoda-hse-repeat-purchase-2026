"""Inter-purchase rhythm, regularity, and seasonality alignment features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATE_COL, ID_COL
from src.features.base import FeatureContext


class TemporalRhythmFeatureBlock:
    name = "temporal"

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        b = ctx.baskets
        customers = pd.Index(ctx.targets[ID_COL].unique(), name=ID_COL)
        if len(b) == 0:
            return pd.DataFrame(index=customers)

        feats = pd.DataFrame(index=customers)

        # Inter-purchase gaps (baskets sorted ascending by order_date per customer)
        b_tmp = b[[ID_COL, DATE_COL, "order_date", "days_before_cutoff", "days_before_scoring"]].copy()
        b_tmp["prev_order_date"] = b_tmp.groupby(ID_COL, sort=False)["order_date"].shift(1)
        b_tmp["gap_days"] = (b_tmp["order_date"] - b_tmp["prev_order_date"]).dt.days

        gaps = b_tmp.dropna(subset=["gap_days"])
        if len(gaps) > 0:
            g_grp = gaps.groupby(ID_COL, sort=False)["gap_days"]
            gap_agg = g_grp.agg(
                gap_mean="mean",
                gap_std="std",
                gap_min="min",
                gap_max="max",
                gap_median="median",
                gap_last="last",
            )
            feats = feats.join(gap_agg, how="left")
        else:
            for c in ("gap_mean", "gap_std", "gap_min", "gap_max", "gap_median", "gap_last"):
                feats[c] = np.nan

        recency = b_tmp.groupby(ID_COL, sort=False)["days_before_cutoff"].min()
        feats["gap_cv"] = feats["gap_std"] / (feats["gap_mean"] + 1.0)
        feats["recency_over_gap_mean"] = recency / (feats["gap_mean"] + 1.0)
        feats["recency_over_gap_median"] = recency / (feats["gap_median"] + 1.0)
        feats["recency_minus_gap_mean"] = recency - feats["gap_mean"]
        feats["recency_zscore_gap"] = (recency - feats["gap_mean"]) / (
            feats["gap_std"].fillna(feats["gap_mean"]).clip(lower=7.0)
        )
        feats["gap_trend_last_over_mean"] = feats["gap_last"] / (feats["gap_mean"] + 1.0)

        # Active calendar months & quarters
        b_tmp["ym"] = b_tmp["order_date"].dt.year * 12 + b_tmp["order_date"].dt.month
        b_tmp["yq"] = b_tmp["order_date"].dt.year * 4 + b_tmp["order_date"].dt.quarter
        feats["active_months"] = b_tmp.groupby(ID_COL, sort=False)["ym"].nunique()
        feats["active_quarters"] = b_tmp.groupby(ID_COL, sort=False)["yq"].nunique()

        # Weekend shopping share
        is_weekend = b_tmp["order_date"].dt.dayofweek >= 5
        feats["weekend_order_share"] = is_weekend.groupby(b_tmp[ID_COL]).mean()

        # Same 3-month target season 1 year ago:
        # target window is (scoring_date, scoring_date + 90d], so 1 year earlier is
        # days_before_scoring in [275, 365]
        same_season_1y = b_tmp["days_before_scoring"].between(275, 365)
        feats["orders_same_season_1y_ago"] = (
            same_season_1y.groupby(b_tmp[ID_COL]).sum().reindex(customers, fill_value=0)
        )
        feats["bought_same_season_1y_ago"] = (feats["orders_same_season_1y_ago"] > 0).astype(
            np.int8
        )

        # Same calendar quarter/month alignment with target 3-month window
        order_month = b_tmp["order_date"].dt.month
        scoring_month = b_tmp[DATE_COL].dt.month
        # Target months are scoring_month, scoring_month+1, scoring_month+2 (mod 12)
        m_diff = (order_month - scoring_month) % 12
        in_target_season = m_diff.isin([0, 1, 2])
        feats["orders_in_target_season_months"] = (
            in_target_season.groupby(b_tmp[ID_COL]).sum().reindex(customers, fill_value=0)
        )
        feats["share_orders_in_target_season"] = (
            in_target_season.groupby(b_tmp[ID_COL]).mean().reindex(customers, fill_value=0.0)
        )

        # Cyclic scoring month (safe seasonal indicator without raw date leak)
        target_months = pd.to_datetime(ctx.targets.set_index(ID_COL)[DATE_COL]).dt.month
        feats["scoring_month_sin"] = np.sin(2.0 * np.pi * target_months / 12.0)
        feats["scoring_month_cos"] = np.cos(2.0 * np.pi * target_months / 12.0)

        return feats
