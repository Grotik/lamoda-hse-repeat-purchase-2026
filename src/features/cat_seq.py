"""Cutoff-safe sequences of primary basket categories and brands."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ID_COL
from src.features.base import FeatureContext
from src.features.cat_cycles import _cycle_stats, _in_zone


def basket_sequence(orders: pd.DataFrame, baskets: pd.DataFrame, column: str) -> pd.DataFrame:
    """Find the item majority for every basket and the lengths of consecutive runs."""
    keys = [ID_COL, "order_id"]
    counts = orders.groupby([*keys, column], sort=False, observed=True).size().reset_index(name="items")
    primary = counts.sort_values(["items", column], ascending=[False, True]).drop_duplicates(keys)
    sequence = baskets[[*keys, "days_before_scoring"]].merge(
        primary[[*keys, column]].rename(columns={column: "primary"}), on=keys, how="left",
    )
    ids = sequence[ID_COL]
    label = sequence["primary"]
    previous = label.groupby(ids, sort=False).shift()
    equal = label.eq(previous).fillna(False)
    run = (~equal).groupby(ids, sort=False).cumsum()
    return sequence.assign(
        rev=sequence.groupby(ID_COL, sort=False).cumcount(ascending=False),
        switch=label.notna() & previous.notna() & ~equal,
        run_id=run,
        run_len=label.groupby([ids, run], sort=False, observed=True).transform("count"),
    )


def overall_cycles(baskets: pd.DataFrame) -> pd.DataFrame:
    by_customer = baskets.groupby(ID_COL, sort=False)
    dates = pd.to_datetime(baskets["order_date"])
    gaps = dates.groupby(baskets[ID_COL], sort=False).diff().dt.days
    median = gaps.groupby(baskets[ID_COL], sort=False).median()
    recency = by_customer["days_before_scoring"].min()
    phase = median - recency
    return pd.DataFrame({
        "ov_nord": by_customer.size(),
        "ov_rec": recency,
        "ov_gmed": median,
        "ov_pmed": phase,
        "ov_gmed_ge14": median.ge(14.0),
        "ov_active": median.ge(14.0) & _in_zone(phase),
    })


def sequence_summary(sequence: pd.DataFrame, customers: pd.Index) -> pd.DataFrame:
    last = sequence.loc[sequence["rev"].eq(0)].set_index(ID_COL)
    tails = sequence.loc[sequence["rev"].lt(4)]
    primary = tails.set_index([ID_COL, "rev"])["primary"].unstack().reindex(
        index=customers, columns=range(4),
    )
    by_customer = sequence.groupby(ID_COL, sort=False)
    switches = by_customer["switch"].sum().reindex(customers, fill_value=0)
    comparisons = by_customer.size().reindex(customers, fill_value=0).sub(1).clip(lower=1)
    return pd.DataFrame({
        "last_ord_switched_cat": last["switch"].reindex(customers, fill_value=False),
        "cat_switch_rate": switches / comparisons,
        "cat_switch_cnt": switches,
        "last_cat_streak_len": last["run_len"].reindex(customers, fill_value=0),
        "c0_eq_c1": primary[0].notna() & primary[0].eq(primary[1]).fillna(False),
        "c1_eq_c2": primary[1].notna() & primary[1].eq(primary[2]).fillna(False),
        "c2_eq_c3": primary[2].notna() & primary[2].eq(primary[3]).fillna(False),
        "c0_eq_c2": primary[0].notna() & primary[0].eq(primary[2]).fillna(False),
    }, index=customers)


class CategorySequenceFeatureBlock:
    name = "cat_seq"

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        customers = pd.Index(ctx.targets[ID_COL].unique(), name=ID_COL)
        overall = overall_cycles(ctx.baskets).reindex(customers)
        orders = overall["ov_nord"].fillna(0)
        median = overall["ov_gmed"]
        phase = overall["ov_pmed"]
        ge14 = median.ge(14)
        active = ge14 & _in_zone(phase)
        cliff = pd.DataFrame({
            "ov_gmed_ge14": ge14,
            "ov_active_z15": active,
            "ov_gmed_minus_14": median - 14,
            "ov_active_x_pmed": phase.where(active, -999),
            "ov_active_x_nord": orders.where(active, 0),
            "ov_not_active_high_vip": ~active & orders.ge(16),
            "ov_gmed_lt14_in_z15": median.lt(14) & _in_zone(phase),
        })

        seq = basket_sequence(ctx.orders, ctx.baskets, "category")
        summary = sequence_summary(seq, customers)
        last = seq.loc[seq["rev"].eq(0)].set_index(ID_COL).reindex(customers)
        recent_switches = seq.loc[seq["rev"].lt(4)].groupby(ID_COL)["switch"].sum()
        recent_denominator = orders.clip(upper=5).sub(1).clip(lower=1)
        streak = summary["last_cat_streak_len"]
        ge3 = streak.ge(3)
        last_switch = summary["last_ord_switched_cat"]
        active_rows = seq.loc[seq["primary"].notna()]
        by_category = active_rows.groupby([ID_COL, "primary"], observed=True).agg(
            count=("rev", "size"), recency=("days_before_scoring", "min"),
        ).reset_index()
        dominant = (
            by_category.sort_values(["count", "primary"], ascending=[False, True])
            .drop_duplicates(ID_COL).set_index(ID_COL).reindex(customers)
        )
        last_is_dom = last["primary"].notna() & last["primary"].eq(dominant["primary"]).fillna(False)
        run_count = (
            active_rows.drop_duplicates([ID_COL, "run_id"]).groupby(ID_COL)
            .size().reindex(customers, fill_value=0)
        )
        ncat = {
            f"ncat_last{k}": seq.loc[seq["rev"].lt(k)].groupby(ID_COL)["primary"]
            .nunique().reindex(customers, fill_value=0)
            for k in (3, 5, 10)
        }

        items = ctx.orders.loc[ctx.orders["category"].notna()]
        category_events = items.drop_duplicates([ID_COL, "category", "order_id"]).sort_values(
            ["order_date", "order_id"],
        )
        last_keys = pd.MultiIndex.from_arrays([customers, last["primary"]], names=[ID_COL, "category"])
        last_cycle = _cycle_stats(category_events).reindex(last_keys).set_axis(customers)
        sequences = summary.assign(
            cat_switch_rate_last5=recent_switches.reindex(customers, fill_value=0) / recent_denominator,
            last_cat_streak_ge3=ge3,
            last_cat_streak_ge4=streak.ge(4),
            last_cat_streak_share=streak / orders.clip(lower=1),
            max_cat_run_len=seq.groupby(ID_COL)["run_len"].max().reindex(customers, fill_value=0),
            n_cat_runs=run_count,
            n_cat_runs_ratio=run_count / orders.clip(lower=1),
            streak_ge3_x_ov_pmed=phase.where(ge3, -999),
            streak_ge3_x_ov_active=ge3 & active,
            streak_ge3_x_in_core=ge3 & phase.gt(20) & phase.le(70),
            streak_ge3_x_in_dead=ge3 & phase.ge(90) & phase.lt(105),
            streak_ge3_x_in_lag15=ge3 & _in_zone(phase) & phase.le(0),
            **ncat,
            dom_rec_diff=dominant["recency"] - overall["ov_rec"],
            last_is_dom_and_no_sw=last_is_dom & ~last_switch,
            last_is_dom_and_sw=last_is_dom & last_switch,
            ov_active_x_last_sw=active & last_switch,
            lc_active=last_cycle["gmed"].ge(14) & _in_zone(last_cycle["pmed"]),
            lc_pmed=last_cycle["pmed"],
            lc_gmed=last_cycle["gmed"],
        )

        brand = basket_sequence(ctx.orders, ctx.baskets, "brand")
        last_brand = brand.loc[brand["rev"].eq(0)].set_index(ID_COL)
        brand_features = pd.DataFrame({
            "brand_last_sw": last_brand["switch"].reindex(customers, fill_value=False),
            "brand_streak": last_brand["run_len"].reindex(customers, fill_value=0),
        })
        return pd.concat([cliff, sequences, brand_features], axis=1).astype(np.float32)
