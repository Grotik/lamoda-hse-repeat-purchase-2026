"""Multi-window RFM, basket, exponential decay, discount & loyalty features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ID_COL
from src.features.base import FeatureContext


WINDOWS = (30, 60, 90, 180, 365)
DECAY_HALFLIVES = (30.0, 90.0, 180.0, 365.0)


class RFMFeatureBlock:
    name = "rfm"

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        b = ctx.baskets
        items = ctx.orders
        customers = pd.Index(ctx.targets[ID_COL].unique(), name=ID_COL)
        if len(b) == 0:
            return pd.DataFrame(index=customers)

        # Overall basket-level RFM
        grp = b.groupby(ID_COL, sort=False)
        feats = pd.DataFrame(index=customers)

        agg = grp.agg(
            recency_days=("days_before_cutoff", "min"),
            tenure_days=("days_before_cutoff", "max"),
            n_orders=("order_id", "count"),
            total_spend=("basket_price", "sum"),
            mean_order_value=("basket_price", "mean"),
            std_order_value=("basket_price", "std"),
            max_order_value=("basket_price", "max"),
            min_order_value=("basket_price", "min"),
            total_items=("basket_items", "sum"),
            mean_basket_items=("basket_items", "mean"),
            max_basket_items=("basket_items", "max"),
            mean_discount=("basket_mean_discount", "mean"),
            std_discount=("basket_mean_discount", "std"),
            max_discount=("basket_max_discount", "max"),
            mean_loyalty=("basket_mean_loyalty", "mean"),
            max_loyalty=("basket_max_loyalty", "max"),
            min_loyalty=("basket_mean_loyalty", "min"),
        )
        feats = feats.join(agg, how="left")

        # Last order & first order snapshot (baskets are sorted chronologically per customer)
        last_ord = grp.last()
        first_ord = grp.first()
        feats["last_order_value"] = last_ord["basket_price"]
        feats["last_order_items"] = last_ord["basket_items"]
        feats["last_order_discount"] = last_ord["basket_mean_discount"]
        feats["last_order_loyalty"] = last_ord["basket_mean_loyalty"]
        feats["first_order_value"] = first_ord["basket_price"]
        feats["first_order_loyalty"] = first_ord["basket_mean_loyalty"]

        # Trajectory / ratios
        feats["active_span_days"] = feats["tenure_days"] - feats["recency_days"]
        feats["orders_per_active_year"] = feats["n_orders"] / (
            np.maximum(feats["tenure_days"], 30.0) / 365.0
        )
        feats["spend_per_active_year"] = feats["total_spend"] / (
            np.maximum(feats["tenure_days"], 30.0) / 365.0
        )
        feats["last_to_mean_aov_ratio"] = feats["last_order_value"] / (
            feats["mean_order_value"] + 1.0
        )
        feats["loyalty_delta_last_first"] = (
            feats["last_order_loyalty"] - feats["first_order_loyalty"]
        )
        feats["loyalty_delta_last_max"] = (
            feats["last_order_loyalty"] - feats["max_loyalty"]
        )
        feats["discount_delta_last_mean"] = (
            feats["last_order_discount"] - feats["mean_discount"]
        )
        feats["log1p_total_spend"] = np.log1p(np.maximum(feats["total_spend"], 0.0))
        feats["log1p_n_orders"] = np.log1p(np.maximum(feats["n_orders"], 0.0))

        # Item-level price & discount distributions
        item_grp = items.groupby(ID_COL, sort=False)
        feats["mean_item_price"] = item_grp["paid_price"].mean()
        feats["std_item_price"] = item_grp["paid_price"].std()
        feats["zero_discount_item_share"] = (
            items["discount_percent"].fillna(0).eq(0).groupby(items[ID_COL]).mean()
        )
        feats["has_loyalty_item_share"] = (
            items["loyalty_percent"].fillna(0).gt(0).groupby(items[ID_COL]).mean()
        )

        # Multi-window RFM relative to cutoff_date
        for w in WINDOWS:
            sub = b.loc[b["days_before_cutoff"] <= w]
            w_grp = sub.groupby(ID_COL, sort=False)
            feats[f"orders_{w}d"] = w_grp["order_id"].count().reindex(customers, fill_value=0)
            feats[f"spend_{w}d"] = w_grp["basket_price"].sum().reindex(customers, fill_value=0.0)
            feats[f"items_{w}d"] = w_grp["basket_items"].sum().reindex(customers, fill_value=0)
            feats[f"aov_{w}d"] = feats[f"spend_{w}d"] / np.maximum(feats[f"orders_{w}d"], 1)

        # Recency momentum / acceleration ratios
        feats["orders_ratio_30_90"] = feats["orders_30d"] / (feats["orders_90d"] + 1e-5)
        feats["orders_ratio_90_365"] = feats["orders_90d"] / (feats["orders_365d"] + 1e-5)
        feats["orders_ratio_180_all"] = feats["orders_180d"] / (feats["n_orders"] + 1e-5)
        feats["spend_ratio_90_365"] = feats["spend_90d"] / (feats["spend_365d"] + 1.0)
        feats["spend_ratio_180_all"] = feats["spend_180d"] / (feats["total_spend"] + 1.0)

        # Exponentially decayed activity & spend scores (smooth RFM)
        ages = b["days_before_cutoff"].to_numpy(dtype=np.float64)
        prices = b["basket_price"].to_numpy(dtype=np.float64)
        cust_ids = b[ID_COL].to_numpy()
        for hl in DECAY_HALFLIVES:
            lam = np.log(2.0) / hl
            w_decay = np.exp(-lam * np.maximum(ages, 0.0))
            tmp = pd.DataFrame(
                {
                    ID_COL: cust_ids,
                    "dec_ord": w_decay,
                    "dec_spend": w_decay * prices,
                }
            ).groupby(ID_COL, sort=False).sum()
            hl_int = int(hl)
            feats[f"decay_orders_hl{hl_int}"] = tmp["dec_ord"].reindex(customers, fill_value=0.0)
            feats[f"decay_spend_hl{hl_int}"] = tmp["dec_spend"].reindex(customers, fill_value=0.0)

        return feats
