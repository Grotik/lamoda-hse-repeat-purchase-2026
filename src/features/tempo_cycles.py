"""Cutoff-relative order cycles and customer behavior features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ID_COL
from src.features.base import FeatureContext


class TempoCyclesFeatureBlock:
    name = "tempo_cycles"

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        customers = pd.Index(ctx.targets[ID_COL].unique(), name=ID_COL)
        baskets, orders = ctx.baskets, ctx.orders
        basket_groups = baskets.groupby(ID_COL, sort=False)
        order_count = basket_groups.size()
        recency = basket_groups[["days_before_scoring", "days_before_cutoff"]].min()
        rec_sc = recency["days_before_scoring"]
        rec_cut = recency["days_before_cutoff"]
        feats = pd.DataFrame(index=customers)

        # Baskets are chronologically ordered by build_order_baskets.
        order_dates = pd.to_datetime(baskets["order_date"])
        gaps = baskets[[ID_COL]].assign(
            days=order_dates.sub(order_dates.groupby(baskets[ID_COL], sort=False).shift()).dt.days,
            previous_age=basket_groups["days_before_cutoff"].shift(),
        ).dropna(subset=["days"])
        gap_groups = gaps.groupby(ID_COL, sort=False)
        gap_days = gap_groups["days"]
        median = gap_days.median()
        positive_median = median.where(median.gt(0))
        p_med = median - rec_sc
        d_med = rec_cut - median
        feats["p_med"] = p_med
        feats["d_med"] = d_med
        feats["p_mean"] = gap_days.mean() - rec_sc
        feats["p_q25"] = gap_days.quantile(0.25) - rec_sc
        feats["p_q75"] = gap_days.quantile(0.75) - rec_sc
        for n in (3, 5):
            feats[f"p_m{n}"] = gap_groups.tail(n).groupby(ID_COL, sort=False)["days"].median() - rec_sc
        feats["p_nz"] = gaps.loc[gaps["days"].gt(0)].groupby(ID_COL, sort=False)["days"].median() - rec_sc
        # A gap belongs to the 365-day window only when its older endpoint does.
        feats["p_365"] = (
            gaps.loc[gaps["previous_age"].le(365)].groupby(ID_COL, sort=False)["days"].median() - rec_sc
        )
        feats["p_2med"] = 2 * median - rec_sc
        feats["p_3med"] = 3 * median - rec_sc
        feats["phase_med"] = rec_sc.mod(positive_median) / positive_median
        feats["n_cycles_90"] = 90 / (median + 1)

        p_med, d_med = feats["p_med"], feats["d_med"]
        in_core = p_med.gt(20) & p_med.le(70)
        in_dead = p_med.ge(90) & p_med.lt(105)
        in_lag = p_med.gt(-15.0) & p_med.le(0.0)
        feats["p_med_abs45"] = (p_med - 45).abs()
        feats["p_med_dist_core"] = (p_med - p_med.clip(20, 70)).abs()
        feats["p_med_in_win"] = p_med.gt(0) & p_med.le(90)
        feats["p_med_in_core"] = in_core
        feats["p_med_in_dead"] = in_dead
        feats["p_med_in_lag"] = in_lag
        feats["p_med_in_z15"] = p_med.gt(-15.0) & p_med.lt(105.0)
        feats["d_med_ge1"] = d_med.ge(1.0)
        feats["p_med_over_g_med"] = p_med / positive_median
        feats["d_med_over_g_med"] = d_med / positive_median
        feats["g_med_x_in_lag"] = median.reindex(customers).where(in_lag, -1)

        # Category purity uses the broad category, matching the EDA segment.
        category = orders.groupby([ID_COL, "category"], sort=False, observed=True)
        category_stats = category.agg(
            items=("order_id", "size"),
            orders=("order_id", "nunique"),
            spend=("paid_price", "sum"),
        )
        by_customer = category_stats.groupby(level=0, sort=False)
        item_shares = category_stats["items"] / by_customer["items"].transform("sum")
        paid = orders.groupby(ID_COL, sort=False)["paid_price"].sum(min_count=1)
        feats["n_cat_all"] = by_customer.size().reindex(customers, fill_value=0)
        feats["dom_cat_item_share"] = item_shares.groupby(level=0, sort=False).max()
        feats["dom_cat_ord_share"] = by_customer["orders"].max() / order_count
        feats["dom_cat_spend_share"] = by_customer["spend"].max() / paid.where(paid.gt(0))
        feats["cat_hhi"] = item_shares.pow(2).groupby(level=0, sort=False).sum()
        pure = order_count.isin([2, 3]).reindex(customers, fill_value=False) | feats["n_cat_all"].eq(1)
        feats["is_pure_rule_seg"] = pure
        feats["pure_x_p_med"] = p_med.where(pure, -999)
        feats["pure_x_in_core"] = pure & in_core
        feats["pure_x_in_dead"] = pure & in_dead
        feats["dom_share_x_in_core"] = feats["dom_cat_item_share"].where(in_core, 0)
        feats["dom_ord_share_x_in_core"] = feats["dom_cat_ord_share"].where(in_core, 0)

        # Fixed 30-day buckets counted backward from the cutoff.
        month_buckets = baskets["days_before_cutoff"] // 30
        for n in (6, 12, 24):
            feats[f"active_m{n}"] = (
                month_buckets.where(month_buckets.lt(n)).groupby(baskets[ID_COL], sort=False)
                .nunique().reindex(customers, fill_value=0)
            )
        feats["active_m6_ratio"] = feats["active_m6"] / 6
        feats["active_m12_ratio"] = feats["active_m12"] / 12

        loyalty = basket_groups["basket_mean_loyalty"]
        feats["loy_last_ord"] = loyalty.last()
        feats["loy_first_ord"] = loyalty.first()
        feats["loy_max_ord"] = loyalty.max()
        feats["loy_drop_from_max"] = feats["loy_max_ord"] - feats["loy_last_ord"]
        feats["loy_gain_from_first"] = feats["loy_last_ord"] - feats["loy_first_ord"]
        feats["loy_nz_ord_share"] = baskets["basket_mean_loyalty"].gt(0).groupby(baskets[ID_COL]).mean()

        per_order = orders.groupby([ID_COL, "order_id"], sort=False)
        order_categories = per_order["category2"].nunique()
        tryon_ratio = per_order.size() / order_categories.where(order_categories.gt(0))
        tryon_groups = tryon_ratio.groupby(level=0, sort=False)
        feats["tryon_ratio_mean"] = tryon_groups.mean()
        feats["tryon_ratio_max"] = tryon_groups.max()
        product_orders = orders.groupby([ID_COL, "product_id"], sort=False)["order_id"].nunique()
        feats["prod_repeat_cnt"] = (
            product_orders.gt(1).groupby(level=0, sort=False).sum().reindex(customers, fill_value=0)
        )
        feats["has_prod_rep"] = feats["prod_repeat_cnt"].gt(0)

        paid_fraction = (1 - orders["discount_percent"] / 100) * (1 - orders["loyalty_percent"] / 100)
        base_price = orders["paid_price"] / paid_fraction.where(paid_fraction.gt(0))
        base_prices = base_price.groupby(orders[ID_COL], sort=False)
        feats["true_bp_mean"] = base_prices.mean()
        feats["true_bp_median"] = base_prices.median()
        feats["true_bp_max"] = base_prices.max()
        feats["true_bp_sum"] = base_prices.sum(min_count=1)
        feats["true_eff_disc"] = 1 - paid / feats["true_bp_sum"].where(feats["true_bp_sum"].gt(0))
        return feats.astype(np.float32)
