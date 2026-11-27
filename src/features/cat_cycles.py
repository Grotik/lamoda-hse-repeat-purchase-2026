"""Order and purchase-day cycles within a customer's product categories."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ID_COL, LAG_DAYS
from src.features.base import FeatureContext


_KEYS = [ID_COL, "category"]
_MAIN_CATEGORIES = {
    "CLOTHES": "cl",
    "FOOTWEAR": "fw",
    "ACCESSORIES": "ac",
    "PERFUME & BEAUTY": "pb",
    "HOME": "hm",
}
_REPRESENTATIVE_FIELDS = ["pmed", "dmed", "gmed", "rec", "cnt", "p365", "p2med"]
_ORDER_PIVOT_FIELDS = [
    *_REPRESENTATIVE_FIELDS, "pmean", "in_zone", "in_core", "in_dead", "in_lag", "dgt0", "dist45",
]
_DATE_PIVOT_CATEGORIES = ("CLOTHES", "FOOTWEAR", "ACCESSORIES", "PERFUME & BEAUTY")


def _in_zone(phase: pd.Series) -> pd.Series:
    return phase.gt(-(LAG_DAYS + 1)) & phase.lt(105.0)


def _cycle_stats(events: pd.DataFrame) -> pd.DataFrame:
    """Summarize chronologically sorted category events with at least two observations."""
    grouped = events.groupby(_KEYS, sort=False, observed=True)
    gaps = events["order_date"].sub(grouped["order_date"].shift()).dt.days
    previous_age = grouped["days_before_cutoff"].shift()
    stats = events.assign(gap=gaps, gap365=gaps.where(previous_age.le(365))).groupby(
        _KEYS, observed=True
    ).agg(
        cnt=("order_date", "size"),
        rec=("days_before_scoring", "min"),
        gmed=("gap", "median"),
        gmean=("gap", "mean"),
        g365=("gap365", "median"),
    )
    stats = stats.loc[stats["cnt"].ge(2)]
    rec, gmed = stats["rec"], stats["gmed"]
    pmed = gmed - rec
    dmed = rec - LAG_DAYS - gmed
    return stats.assign(
        pmed=pmed,
        dmed=dmed,
        pmean=stats["gmean"] - rec,
        p365=stats["g365"] - rec,
        p2med=2 * gmed - rec,
        dist45=(pmed - 45).abs(),
        dist_core=(pmed - pmed.clip(20, 70)).abs(),
        in_core=pmed.gt(20) & pmed.le(70),
        in_win=pmed.gt(0) & pmed.le(90),
        in_dead=pmed.ge(90) & pmed.lt(105),
        in_lag=pmed.gt(-(LAG_DAYS + 1)) & pmed.le(0.0),
        in_zone=_in_zone(pmed),
        dgt0=dmed.ge(1.0),
    )


def _representatives(
    stats: pd.DataFrame, prefix: str, by: list[str], ascending: list[bool], fields: list[str],
) -> pd.DataFrame:
    ordered = stats.sort_values([*by, "category"], ascending=[*ascending, True])
    return (
        ordered.groupby(level=ID_COL, sort=False).head(1)[fields]
        .droplevel("category").add_prefix(f"{prefix}_")
    )


def _category_pivots(
    stats: pd.DataFrame, prefix: str, categories: tuple[str, ...], fields: list[str],
) -> pd.DataFrame:
    columns = pd.MultiIndex.from_product([fields, categories], names=[None, "category"])
    wide = stats[fields].unstack("category").reindex(columns=columns)
    wide.columns = [f"{prefix}_{_MAIN_CATEGORIES[cat]}_{field}" for field, cat in columns]
    return wide


def _order_features(stats: pd.DataFrame, customers: pd.Index) -> pd.DataFrame:
    by_customer = stats.groupby(level=ID_COL, sort=False)
    aggregates = by_customer.agg(
        cat_n_rep=("cnt", "size"),
        cat_min_dist45=("dist45", "min"),
        cat_max_dist45=("dist45", "max"),
        cat_min_dist_core=("dist_core", "min"),
        cat_min_pmed=("pmed", "min"),
        cat_max_pmed=("pmed", "max"),
        cat_mean_pmed=("pmed", "mean"),
        cat_med_pmed=("pmed", "median"),
        cat_min_dmed=("dmed", "min"),
        cat_max_dmed=("dmed", "max"),
        cat_cnt_core=("in_core", "sum"),
        cat_frac_core=("in_core", "mean"),
        cat_cnt_win=("in_win", "sum"),
        cat_cnt_dead=("in_dead", "sum"),
        cat_any_dead=("in_dead", "max"),
        cat_cnt_lag=("in_lag", "sum"),
        cat_cnt_in_zone=("in_zone", "sum"),
        cat_frac_in_zone=("in_zone", "mean"),
        cat_any_in_zone=("in_zone", "max"),
        cat_cnt_dgt0=("dgt0", "sum"),
        cat_frac_dgt0=("dgt0", "mean"),
        cat_all_dgt0=("dgt0", "min"),
    )
    weighted = stats["pmed"].mul(stats["cnt"]).groupby(level=ID_COL, sort=False).sum()
    weighted_mean = weighted.div(by_customer["cnt"].sum()).rename("cat_wmean_pmed")
    zero_columns = [
        "cat_n_rep", *aggregates.columns[aggregates.columns.str.startswith(
            ("cat_cnt_", "cat_frac_", "cat_any_", "cat_all_")
        )],
    ]
    aggregates = aggregates.reindex(customers)
    aggregates[zero_columns] = aggregates[zero_columns].astype(np.float32).fillna(0)
    return pd.concat([
        aggregates, weighted_mean,
        _representatives(stats, "cat_closest", ["dist45", "rec"], [True, True], _REPRESENTATIVE_FIELDS),
        _representatives(stats, "cat_dom", ["cnt", "rec"], [False, True], [*_REPRESENTATIVE_FIELDS, "pmean"]),
        _representatives(stats, "cat_rec", ["rec"], [True], _REPRESENTATIVE_FIELDS),
        _category_pivots(stats, "cc", tuple(_MAIN_CATEGORIES), _ORDER_PIVOT_FIELDS),
    ], axis=1)


def _date_features(stats: pd.DataFrame, customers: pd.Index) -> pd.DataFrame:
    by_customer = stats.groupby(level=ID_COL, sort=False)
    aggregates = by_customer.agg(
        catu_cnt_in_zone=("in_zone", "sum"),
        catu_frac_in_zone=("in_zone", "mean"),
        catu_cnt_dgt0=("dgt0", "sum"),
        catu_frac_dgt0=("dgt0", "mean"),
        catu_all_dgt0=("dgt0", "min"),
        catu_min_dist45=("dist45", "min"),
        catu_min_pmed=("pmed", "min"),
        catu_max_pmed=("pmed", "max"),
        catu_min_dmed=("dmed", "min"),
        catu_max_dmed=("dmed", "max"),
    ).reindex(customers)
    flags = ["catu_cnt_in_zone", "catu_frac_in_zone", "catu_cnt_dgt0", "catu_frac_dgt0", "catu_all_dgt0"]
    aggregates[flags] = aggregates[flags].astype(np.float32).fillna(0)
    fields = ["pmed", "dmed", "gmed"]
    return pd.concat([
        aggregates,
        _representatives(stats, "catu_rec", ["rec"], [True], fields),
        _representatives(stats, "catu_dom", ["cnt", "rec"], [False, True], fields),
        _category_pivots(stats, "ccu", _DATE_PIVOT_CATEGORIES, ["pmed", "dmed", "dgt0"]),
    ], axis=1)


def _dominant_item_category(items: pd.DataFrame) -> pd.Series:
    """Pick the most frequent item category, breaking ties by category name."""
    counts = items.groupby(_KEYS, observed=True).size().rename("count").reset_index()
    top = counts.sort_values(["count", "category"], ascending=[False, True]).drop_duplicates(ID_COL)
    return top.set_index(ID_COL)["category"].astype("object")


def _interactions(
    items: pd.DataFrame, baskets: pd.DataFrame, cat_zone_count: pd.Series, customers: pd.Index,
) -> pd.DataFrame:
    by_customer = baskets.groupby(ID_COL, sort=False)
    last_orders = by_customer["order_id"].last()
    last_items = items.loc[items["order_id"].eq(items[ID_COL].map(last_orders))]
    last_category = _dominant_item_category(last_items).reindex(customers)
    dominant = _dominant_item_category(items).reindex(customers)
    active = {
        f"cat_active_{days}d": items.loc[items["days_before_cutoff"].le(days)]
        .groupby(ID_COL, sort=False)["category"].nunique().reindex(customers, fill_value=0)
        for days in (90, 180, 365)
    }

    order_dates = pd.to_datetime(baskets["order_date"])
    gaps = order_dates.sub(order_dates.groupby(baskets[ID_COL], sort=False).shift()).dt.days
    median = gaps.groupby(baskets[ID_COL], sort=False).median()
    overall_zone = _in_zone(median - by_customer["days_before_scoring"].min()).reindex(
        customers, fill_value=False
    )
    return pd.DataFrame({
        "last_is_dom_cat": last_category.notna() & last_category.eq(dominant),
        **active,
        "ov_plus_cat_in_zone": overall_zone.astype(np.float32) + cat_zone_count,
        "ov_and_cat_zone0": ~overall_zone & cat_zone_count.eq(0),
    }, index=customers)


class CategoryCyclesFeatureBlock:
    name = "cat_cycles"

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        customers = pd.Index(ctx.targets[ID_COL].unique(), name=ID_COL)
        columns = [*_KEYS, "order_id", "order_date", "days_before_scoring", "days_before_cutoff"]
        items = ctx.orders.loc[ctx.orders["category"].notna(), columns]
        orders = items.drop_duplicates([*_KEYS, "order_id"]).sort_values(["order_date", "order_id"])
        dates = orders.assign(order_date=orders["order_date"].dt.normalize()).drop_duplicates(
            [*_KEYS, "order_date"], keep="last"
        )
        order_features = _order_features(_cycle_stats(orders), customers)
        date_features = _date_features(_cycle_stats(dates), customers)
        interactions = _interactions(items, ctx.baskets, order_features["cat_cnt_in_zone"], customers)
        return pd.concat([order_features, date_features, interactions], axis=1).astype(np.float32)
