"""Customer-local changes in purchase cadence, spending, and loyalty."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ID_COL
from src.features.base import FeatureContext


def _positive_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.div(denominator.where(denominator.gt(0)))


class VipChurnFeatureBlock:
    name = "vip_churn"

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        customers = pd.Index(ctx.targets[ID_COL].unique(), name=ID_COL)
        baskets = ctx.baskets  # build_order_baskets supplies chronological order.
        ids = baskets[ID_COL]
        age = baskets["days_before_cutoff"].astype(np.float64)
        by_customer = baskets.groupby(ID_COL, sort=False)
        recency = age.groupby(ids, sort=False).min()
        tenure = age.groupby(ids, sort=False).max()
        last = by_customer.tail(1).set_index(ID_COL)

        days = pd.to_datetime(baskets["order_date"]).groupby(ids, sort=False).diff().dt.days
        gaps = pd.DataFrame({ID_COL: ids, "days": days, "age": age}).dropna(subset=["days"])
        gap_ids = gaps[ID_COL]
        by_gap = gaps.groupby(ID_COL, sort=False)
        rev = by_gap.cumcount(ascending=False)
        median = by_gap["days"].median()
        max_gap = by_gap["days"].max()
        last_gap = by_gap["days"].last()
        previous = gaps.loc[rev.eq(1)].set_index(ID_COL)["days"]
        last2 = gaps.loc[rev.lt(2)].groupby(ID_COL, sort=False)["days"].median()
        last3 = gaps.loc[rev.lt(3)].groupby(ID_COL, sort=False)["days"]
        earlier3 = gaps.loc[rev.ge(3)].groupby(ID_COL, sort=False)["days"]
        median3 = last3.median()
        earlier_median3 = earlier3.median()
        last5 = gaps.loc[rev.lt(5)].groupby(ID_COL, sort=False)["days"].median()
        earlier5 = gaps.loc[rev.ge(5)].groupby(ID_COL, sort=False)["days"].median()

        out = pd.DataFrame(index=customers)
        out["vip_g_accel_3"] = _positive_ratio(median3, earlier_median3)
        out["vip_g_accel_3_diff"] = median3 - earlier_median3
        out["vip_g_mean_accel_3"] = _positive_ratio(last3.mean(), earlier3.mean())
        out["vip_g_accel_5"] = _positive_ratio(last5, earlier5)
        out["vip_g_last_div_prev"] = _positive_ratio(last_gap, previous)
        out["vip_g_last_div_gmed"] = _positive_ratio(last_gap, median)
        out["vip_g_last2_div_gmed"] = _positive_ratio(last2, median)
        out["vip_rec_div_glast"] = _positive_ratio(recency, last_gap)
        out["vip_rec_div_gmax"] = _positive_ratio(recency, max_gap)
        out["vip_rec_minus_gmax"] = recency - max_gap
        out["vip_rec_div_gq75"] = _positive_ratio(recency, by_gap["days"].quantile(0.75))
        out["vip_rec_div_glast3"] = _positive_ratio(recency, median3)
        out["vip_rec_minus_glast3"] = recency - median3

        # Negative reverse position increases with time; centering removes the intercept.
        tail = gaps.loc[rev.lt(5)]
        tail_ids = tail[ID_COL]
        x = -rev.loc[tail.index].astype(np.float64)
        centered = x - x.groupby(tail_ids, sort=False).transform("mean")
        out["vip_gap_slope5"] = _positive_ratio(
            (centered * tail["days"]).groupby(tail_ids, sort=False).sum(),
            centered.pow(2).groupby(tail_ids, sort=False).sum(),
        )
        change = by_gap["days"].diff()
        out["vip_frac_gap_inc"] = change.gt(0).where(change.notna()).groupby(gap_ids, sort=False).mean()
        max_ends = gaps.loc[gaps["days"].eq(gap_ids.map(max_gap))]
        # Use the newer endpoint of the most recent maximum gap in a tie.
        out["vip_days_since_max_gap"] = max_ends.groupby(ID_COL, sort=False)["age"].min()

        # Tenure is first minus lag, in scoring-date coordinates.
        tx_div_t = _positive_ratio(tenure - recency, tenure)
        out["vip_bgnbd_tx_div_T"] = tx_div_t
        repeat_orders = by_customer.size().sub(1).clip(upper=30)
        out["vip_bgnbd_palive"] = tx_div_t.pow(repeat_orders).where(tx_div_t.notna())
        out["vip_exp_haz_med"] = np.exp(-_positive_ratio(recency, median))
        out["vip_exp_haz_last3"] = np.exp(-_positive_ratio(recency, median3))

        # Compare adjacent windows of the same length, measured back from cutoff.
        for days_back in (30, 60, 90):
            recent = age.le(days_back)
            prior = age.gt(days_back) & age.le(2 * days_back)
            out[f"vip_ord_accel_{days_back}"] = _positive_ratio(
                recent.groupby(ids, sort=False).sum(), prior.groupby(ids, sort=False).sum(),
            )
        spend = baskets["basket_price"].astype(np.float64)
        out["vip_spend_accel_90"] = _positive_ratio(
            spend.where(age.le(90), 0).groupby(ids, sort=False).sum(),
            spend.where(age.gt(90) & age.le(180), 0).groupby(ids, sort=False).sum(),
        )
        out["vip_last_spend_ratio"] = _positive_ratio(last["basket_price"], by_customer["basket_price"].mean())
        out["vip_last_items_ratio"] = _positive_ratio(last["basket_items"], by_customer["basket_items"].mean())
        out["vip_loy_drop"] = last["basket_mean_loyalty"] - by_customer["basket_mean_loyalty"].max()
        out["vip_disc_delta"] = last["basket_mean_discount"] - by_customer["basket_mean_discount"].mean()
        out["vip_gmed_lt7"] = median.reindex(customers).lt(7)
        out["vip_gmed_lt14_x_accel3"] = out["vip_g_accel_3"].where(median.reindex(customers).lt(14), 0)
        return out.astype(np.float32)
