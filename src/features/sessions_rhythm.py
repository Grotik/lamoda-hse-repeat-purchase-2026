"""Shopping episodes, calendar rhythm, and repeat-purchase proxies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammainc

from src.config import ID_COL
from src.features.base import FeatureContext
from src.features.rfm import WINDOWS


class SessionsRhythmFeatureBlock:
    name = "sessions_rhythm"

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        customers = pd.Index(ctx.targets[ID_COL].unique(), name=ID_COL)
        feats = pd.DataFrame(index=customers)

        # The shared basket builder sorts by customer and order date after cutoff filtering.
        baskets = ctx.baskets[[ID_COL, "order_date", "cutoff_date"]].copy()
        for col in ("order_date", "cutoff_date"):
            baskets[col] = pd.to_datetime(baskets[col]).dt.normalize()
        baskets["age_days"] = (baskets["cutoff_date"] - baskets["order_date"]).dt.days
        basket_groups = baskets.groupby(ID_COL, sort=False)
        n_orders = basket_groups.size().reindex(customers, fill_value=0)
        recency = basket_groups["age_days"].min().reindex(customers)
        tenure = basket_groups["age_days"].max().reindex(customers)

        day_key = [ID_COL, "order_date"]
        days = baskets.drop_duplicates(day_key).copy()
        day_groups = days.groupby(ID_COL, sort=False)
        feats["n_order_days"] = day_groups.size().reindex(customers, fill_value=0)
        feats["orders_per_order_day"] = n_orders / feats["n_order_days"].clip(lower=1)
        same_day = baskets.duplicated(day_key, keep=False)
        feats["same_day_order_share"] = (
            same_day.groupby(baskets[ID_COL], sort=False).mean().reindex(customers, fill_value=0)
        )

        gap_days = basket_groups["order_date"].diff().dt.days
        gap_after_session = gap_days.gt(7)
        start_7d = gap_days.isna() | gap_after_session
        start_14d = gap_days.isna() | gap_days.gt(14)
        for threshold, starts in ((7, start_7d), (14, start_14d)):
            session_count = starts.groupby(baskets[ID_COL], sort=False).sum().reindex(
                customers, fill_value=0
            )
            feats[f"n_sessions_{threshold}d"] = session_count
            feats[f"orders_per_session_{threshold}d"] = n_orders / session_count.clip(lower=1)
        gap_count = (n_orders - 1).clip(lower=1)
        for threshold in (3, 7):
            burst_count = gap_days.le(threshold).groupby(baskets[ID_COL], sort=False).sum()
            feats[f"burst_order_share_{threshold}d"] = (
                burst_count.reindex(customers, fill_value=0) / gap_count
            )

        # Date each episode by its last order for window counts and decay.
        sessions_7d = baskets.loc[start_7d.shift(-1, fill_value=True)]
        session_ages = sessions_7d["age_days"]
        for window in WINDOWS:
            counts = session_ages.le(window).groupby(sessions_7d[ID_COL], sort=False).sum()
            feats[f"sessions7_{window}d"] = counts.reindex(customers, fill_value=0)
        for events, prefix, half_lives in (
            (sessions_7d, "sessions7", WINDOWS),
            (days, "days", (60, 180)),
            (baskets, "orders", (60, 270)),
        ):
            for half_life in half_lives:
                weights = np.exp2(-events["age_days"] / half_life)
                decayed_count = weights.groupby(events[ID_COL], sort=False).sum()
                feats[f"decay_{prefix}_hl{half_life}"] = decayed_count.reindex(
                    customers, fill_value=0.0
                )

        # The first order of a session measures the interval since the previous session ended.
        session_gaps = gap_days[gap_after_session].groupby(
            baskets.loc[gap_after_session, ID_COL], sort=False
        )
        feats = feats.join(
            session_gaps.agg(
                s7_gap_mean="mean",
                s7_gap_median="median",
                s7_gap_std="std",
                s7_gap_min="min",
                s7_gap_max="max",
                s7_gap_last="last",
            )
        )
        gap_mean = feats["s7_gap_mean"]
        gap_std = feats["s7_gap_std"]
        feats["s7_gap_cv"] = gap_std / (gap_mean + 1.0)
        feats["recency_over_s7_gap_mean"] = recency / (gap_mean + 1.0)
        feats["recency_over_s7_gap_median"] = recency / (feats["s7_gap_median"] + 1.0)
        feats["recency_minus_s7_gap_mean"] = recency - gap_mean
        feats["recency_zscore_s7_gap"] = (recency - gap_mean) / gap_std.fillna(gap_mean).clip(lower=7.0)

        day_rank = day_groups.cumcount(ascending=False) + 1
        last_days = (
            days.loc[day_rank <= 5].assign(day_rank=day_rank)
            .pivot(index=ID_COL, columns="day_rank", values="age_days")
            .reindex(index=customers, columns=range(1, 6))
        )
        for rank in range(1, 6):
            feats[f"last{rank}_days_ago"] = last_days[rank]
        for rank in range(1, 4):
            feats[f"last_day_gap_{rank}"] = last_days[rank + 1] - last_days[rank]
        feats["day_gap_diff_1_2"] = feats["last_day_gap_1"] - feats["last_day_gap_2"]
        feats["day_gap_ratio_1_2"] = feats["last_day_gap_1"] / feats["last_day_gap_2"]

        days["week"] = days["order_date"].dt.to_period("W-SUN")
        days["month"] = days["order_date"].dt.year * 12 + days["order_date"].dt.month
        feats["active_weeks_all"] = day_groups["week"].nunique().reindex(customers, fill_value=0)
        recent_days = days.loc[days["age_days"] <= 180]
        feats["active_weeks_180d"] = (
            recent_days.groupby(ID_COL, sort=False)["week"].nunique().reindex(customers, fill_value=0)
        )
        for window in (90, 180, 365):
            recent_days = days.loc[days["age_days"] <= window]
            active_months = recent_days.groupby(ID_COL, sort=False)["month"].nunique()
            feats[f"active_months_{window}d"] = active_months.reindex(customers, fill_value=0)
        feats["active_month_density"] = (
            day_groups["month"].nunique().reindex(customers, fill_value=0) / (tenure.fillna(0) / 30 + 1)
        )

        cutoff = day_groups["cutoff_date"].last()
        cutoff_month = cutoff.dt.year * 12 + cutoff.dt.month
        month_gap = cutoff_month - day_groups["month"].last()
        feats["months_since_last_order_month"] = month_gap
        months = days.drop_duplicates([ID_COL, "month"])
        month_groups = months.groupby(ID_COL, sort=False)
        months_from_latest = month_groups["month"].transform("last") - months["month"]
        # The month offset exceeds the reverse rank as soon as a month is skipped.
        in_streak = months_from_latest.eq(month_groups.cumcount(ascending=False))
        streak = in_streak.groupby(months[ID_COL], sort=False).sum()
        feats["recent_active_month_streak"] = streak.where(month_gap.between(0, 1), 0).reindex(
            customers, fill_value=0
        )

        session_count = feats["n_sessions_7d"]
        rate = session_count / ((tenure.fillna(0) + 30.0) / 90.0)
        alive = 1.0 / (1.0 + np.power(
            recency.clip(lower=1.0) / (tenure + 1.0).clip(lower=1.0),
            session_count.clip(lower=1.0, upper=20.0),
        ))
        feats["tx_rate_per_90d"] = rate
        feats["p_alive_empirical"] = alive
        feats["expected_90d_poisson"] = alive * -np.expm1(-rate)

        # Match gamma moments for a 90-day CDF, with an exponential fallback for missing or zero variance.
        prob_90d = -np.expm1(-90.0 / (gap_mean + 1.0))
        gamma_ok = gap_std.gt(0)
        gamma_mean = gap_mean[gamma_ok]
        gamma_variance = gap_std[gamma_ok].pow(2)
        prob_90d.loc[gamma_ok] = gammainc(
            gamma_mean.pow(2) / gamma_variance, 90.0 * gamma_mean / gamma_variance
        )
        feats["gamma_hazard_90d"] = alive * prob_90d
        return feats.astype(np.float32)


class SessionsCoreFeatureBlock(SessionsRhythmFeatureBlock):
    name = "sessions_core"
    columns = (
        "decay_sessions7_hl180",
        "decay_sessions7_hl90",
        "decay_sessions7_hl365",
        "decay_days_hl180",
        "p_alive_empirical",
        "expected_90d_poisson",
        "orders_per_session_7d",
        "orders_per_session_14d",
        "same_day_order_share",
        "burst_order_share_7d",
        "recency_minus_s7_gap_mean",
        "recency_over_s7_gap_median",
        "s7_gap_cv",
        "active_month_density",
    )

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        return super().build(ctx).loc[:, list(self.columns)]
