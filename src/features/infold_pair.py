"""Customer-grouped, fold-local LightGBM scores for category histories."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ID_COL, LAG_DAYS
from src.data import prepare_customer_orders
from src.features._infold_trees import _CustomerGroupedTreeFeatures, _leave_one_out_scores
from src.features.base import build_order_baskets
from src.features.cat_seq import (
    basket_sequence, deep_sequence_features, overall_cycles, primary_category_cycles,
    sequence_invariants, sequence_summary,
)


_PAIR_KEYS = [ID_COL, "category"]
_CACHE_VERSION = "v5"
_PIVOT_CATEGORIES = {
    "CLOTHES": "cl",
    "FOOTWEAR": "fw",
    "ACCESSORIES": "ac",
    "PERFUME & BEAUTY": "pb",
    "HOME": "hm",
}
_LEAN_SEQUENCE_INPUTS = [
    "ov_eb3", "ov_eb4", "ov_fb0", "ov_c0_eq_c3", "ov_ncat_last3", "ov_ncat_last4",
    "ov_head_run", "ov_second_run", "ov_same_fh", "ov_same_half_diff", "ov_u_active",
    "ov_ncat_first2", "ov_ncat_before_last3", "ov_n_cats_ge2", "ov_last_cat_cnt",
    "ov_max_run_at_head", "ov_p_div_g", "ov_n5_2_2_act",
    "ov_last3_eq3_act", "ov_b3_is1_last3_2_act", "ov_dom_cat_cnt", "ov_second_cat_cnt",
    "ov_min_cat_cnt", "ov_n_cats_ge3", "ov_max_run_dist_tail", "ov_abs_p45", "ov_ncat_last2",
    "ov_wave_on_exact", "ov_n4_multi_act",
]


def _pair_features(orders: pd.DataFrame, category_vocabulary: pd.Index, lag_days: int) -> pd.DataFrame:
    items = orders.loc[orders["category"].notna()]
    item_columns = [
        *_PAIR_KEYS, "order_id", "paid_price", "loyalty_percent", "discount_percent", "brand", "category2",
    ]
    items = items.reindex(columns=item_columns)
    basket_keys = [*_PAIR_KEYS, "order_id"]
    item_means = items.groupby(basket_keys, observed=True).agg(
        basket_loyalty=("loyalty_percent", "mean"),
        basket_discount=("discount_percent", "mean"),
    )
    events = (
        orders.loc[orders["category"].notna(), [
            *basket_keys, "order_date", "days_before_scoring", "days_before_cutoff",
        ]]
        .drop_duplicates(basket_keys).join(item_means, on=basket_keys)
        .sort_values(["order_date", "order_id"])
    )
    events = events.assign(order_day=events["order_date"].dt.normalize())
    groups = events.groupby(_PAIR_KEYS, sort=False, observed=True)
    gaps = events["order_date"].sub(groups["order_date"].shift()).dt.days
    gap365 = gaps.where(groups["days_before_cutoff"].shift().le(365))
    age = events["days_before_cutoff"]
    stats = events.assign(
        gap=gaps, gap365=gap365, positive_gap=gaps.where(gaps.gt(0)),
        within90=age.le(90), within180=age.le(180), within365=age.le(365),
        decay90=np.exp2(-age / 90), decay180=np.exp2(-age / 180),
    ).groupby(_PAIR_KEYS, observed=True).agg(
        cnt=("order_id", "size"),
        ucnt=("order_day", "nunique"),
        rec=("days_before_scoring", "min"),
        first=("days_before_scoring", "max"),
        gmed=("gap", "median"),
        gmean=("gap", "mean"),
        gstd=("gap", "std"),
        glast=("gap", "last"),
        g365=("gap365", "median"),
        gmin=("gap", "min"),
        gmax=("gap", "max"),
        gnz=("positive_gap", "median"),
        ord90=("within90", "sum"),
        ord180=("within180", "sum"),
        ord365=("within365", "sum"),
        dec90=("decay90", "sum"),
        dec180=("decay180", "sum"),
        loy_last=("basket_loyalty", "last"),
        disc_last=("basket_discount", "last"),
    )
    quartiles = gaps.groupby([events[ID_COL], events["category"]], observed=True).quantile([0.25, 0.75])
    quartiles = quartiles.unstack().reindex(columns=[0.25, 0.75]).set_axis(["gq25", "gq75"], axis=1)
    item_stats = items.groupby(_PAIR_KEYS, observed=True).agg(
        sp_sum=("paid_price", "sum"), ni_sum=("order_id", "size"),
        loy_mean=("loyalty_percent", "mean"), disc_mean=("discount_percent", "mean"),
        n_brands=("brand", "nunique"), n_cat2=("category2", "nunique"),
    )
    dates = events.drop_duplicates([*_PAIR_KEYS, "order_day"])
    date_gaps = dates.groupby(_PAIR_KEYS, sort=False, observed=True)["order_day"].diff().dt.days
    date_median = date_gaps.groupby([dates[ID_COL], dates["category"]], observed=True).median()
    stats = pd.concat([stats, quartiles, item_stats, date_median.rename("ugmed")], axis=1)

    rec, gmed, ugmed = stats["rec"], stats["gmed"], stats["ugmed"]
    pmed, upmed = gmed - rec, ugmed - rec
    dmed, udmed = rec - lag_days - gmed, rec - lag_days - ugmed
    zone_start = -(lag_days + 1.0)
    stats = stats.assign(
        pmed=pmed, dmed=dmed, upmed=upmed, udmed=udmed,
        pmean=stats["gmean"] - rec,
        p365=stats["g365"] - rec,
        p2med=2 * gmed - rec,
        dist45=(pmed - 45).abs(),
        dist_core=(pmed - pmed.clip(20, 70)).abs(),
        in_z15=pmed.gt(zone_start) & pmed.lt(105),
        u_in_z15=upmed.gt(zone_start) & upmed.lt(105),
        in_core=pmed.gt(20) & pmed.le(70),
        in_dead=pmed.ge(90) & pmed.lt(105),
        in_lag15=pmed.gt(zone_start) & pmed.le(0),
        dge1=dmed.ge(1.0),
        udge1=udmed.ge(1.0),
        cat_code=category_vocabulary.get_indexer(stats.index.get_level_values("category")),
        pnz=stats["gnz"] - rec,
        gmed_ge14=gmed.ge(14),
        gmed_is_half=gmed.mod(1).eq(0.5),
        g_cv=stats["gstd"] / (stats["gmean"] + 1),
        g_trend=stats["glast"] / (stats["gmean"] + 1),
        aov=stats["sp_sum"] / stats["cnt"],
        items_per_ord=stats["ni_sum"] / stats["cnt"],
        brand_div=stats["n_brands"] / stats["ni_sum"],
        cat2_div=stats["n_cat2"] / stats["ni_sum"],
    )

    baskets = build_order_baskets(orders)
    overall = overall_cycles(baskets)
    overall["ov_ncat"] = stats.groupby(level=ID_COL).size()
    sequence = basket_sequence(orders, baskets, "category")
    seq = sequence_summary(sequence, overall.index)
    context = seq.rename(columns={
        "last_ord_switched_cat": "ov_last_sw1", "cat_switch_rate": "ov_sw_rate",
        "last_cat_streak_len": "ov_streak", "c0_eq_c1": "ov_c0_eq_c1",
        "c1_eq_c2": "ov_c1_eq_c2", "c2_eq_c3": "ov_c2_eq_c3",
    }).drop(columns=["cat_switch_cnt", "c0_eq_c2"])
    context["ov_streak_ge3"] = context["ov_streak"].ge(3)
    cycles = primary_category_cycles(sequence)
    deep = deep_sequence_features(sequence, overall, cycles)
    deep["ov_ncat_last3"] = (
        sequence.loc[sequence["rev"].lt(3)].groupby(ID_COL)["primary"]
        .nunique().reindex(overall.index, fill_value=0)
    )
    invariants = sequence_invariants(
        sequence, overall, deep["ov_ncat_first2"], deep["ov_ncat_last3"],
        cycles["pcnt"].rename_axis(index={"category": "primary"}),
    )
    lean = deep.join(invariants)[_LEAN_SEQUENCE_INPUTS]
    overall = overall.join(context)
    primary = sequence.loc[sequence["primary"].notna()].rename(columns={"primary": "category"})
    rev = primary["rev"]
    primary_stats = primary.assign(
        last3=rev.lt(3), last4=rev.lt(4), last5=rev.lt(5), last=rev.eq(0),
        end_streak=primary["run_len"].where(rev.eq(0), 0),
        first=primary["ord"].eq(0),
        head_streak=primary["run_len"].where(primary["ord"].eq(0), 0),
        second_half=~primary["first_half"],
        first2=primary["ord"].lt(2), before_last3=rev.ge(3),
        longest_run_end=rev.eq(primary[ID_COL].map(invariants["ov_max_run_dist_tail"])),
    ).groupby(_PAIR_KEYS, observed=True).agg(
        c_prim_cnt=("rev", "size"), c_n_since_last=("rev", "min"),
        c_prim_last3=("last3", "sum"), c_prim_last4=("last4", "sum"),
        c_prim_last5=("last5", "sum"), c_max_run=("run_len", "max"),
        is_last_primary=("last", "max"), c_end_streak=("end_streak", "max"),
        c_first_ord_idx=("ord", "min"), c_mean_pos_frac=("pos_frac", "mean"),
        c_is_first_primary=("first", "max"), c_head_streak=("head_streak", "max"),
        c_in_fh_cnt=("first_half", "sum"), c_in_sh_cnt=("second_half", "sum"),
        c_cnt_first2=("first2", "sum"), c_cnt_before_last3=("before_last3", "sum"),
        c_is_max_run_cat=("longest_run_end", "max"),
    ).astype(np.float32)
    ranks = primary_stats["c_prim_cnt"].groupby(level=ID_COL).rank(method="min", ascending=False)
    primary_stats = primary_stats.reindex(stats.index)
    primary_counts = primary_stats.columns.drop(["c_n_since_last", "c_first_ord_idx", "c_mean_pos_frac"])
    primary_stats[primary_counts] = primary_stats[primary_counts].fillna(0)
    primary_stats["c_prim_rank"] = ranks.reindex(stats.index, fill_value=99)
    primary_stats["c_is_dom_prim"] = primary_stats["c_prim_rank"].eq(1)
    primary_stats["c_fh_share"] = primary_stats["c_in_fh_cnt"] / primary_stats["c_prim_cnt"].where(
        primary_stats["c_prim_cnt"].gt(0)
    )
    stats = stats.join([primary_stats, cycles.drop(columns="pcnt")])
    stats = stats.join(overall.join(lean), on=ID_COL)
    totals = stats.groupby(level=ID_COL)[["ni_sum", "sp_sum"]].transform("sum")
    return stats.assign(
        cnt_share=stats["cnt"] / stats["ov_nord"],
        item_share=stats["ni_sum"] / totals["ni_sum"],
        spend_share=stats["sp_sum"] / totals["sp_sum"].where(totals["sp_sum"].ne(0)),
        cnt_eq_nord=stats["cnt"].eq(stats["ov_nord"]),
        rec_diff=stats["rec"] - stats["ov_rec"],
        pmed_minus_ov=stats["pmed"] - stats["ov_pmed"],
        c_p_div_g=stats["c_prim_pmed"] / stats["c_prim_gmed"].clip(lower=1.0),
        c_prim_abs_p45=(stats["c_prim_pmed"] - 45.0).abs(),
    ).astype(np.float32)


def _aggregate_scores(pairs: pd.DataFrame, scores: np.ndarray, extended: bool = False) -> pd.DataFrame:
    p = np.clip(scores, 1e-6, 1.0 - 1e-6)
    ranked = pairs[["cnt", "rec"]].assign(
        p=p, logp=np.log(p), log1m=np.log1p(-p),
    )
    ranked["logit"] = ranked["logp"] - ranked["log1m"]
    out = ranked.groupby(level=ID_COL, sort=False).agg(
        pair_p_min=("p", "min"), pair_p_max=("p", "max"),
        pair_p_mean=("p", "mean"), pair_p_std=("p", "std"),
        pair_logit_min=("logit", "min"), pair_logit_max=("logit", "max"),
        pair_logit_mean=("logit", "mean"), pair_logit_sum=("logit", "sum"),
        pair_logp_sum=("logp", "sum"), pair_log1m_sum=("log1m", "sum"),
    )
    ordered = ranked.sort_values("p")
    second = ordered.groupby(level=ID_COL, sort=False).cumcount().eq(1)
    minimum2 = ordered.loc[second, "p"].droplevel("category")
    out.insert(1, "pair_p_min2", minimum2.reindex(out.index).fillna(out["pair_p_min"]))
    out["pair_p_std"] = out["pair_p_std"].fillna(0.0)
    out.insert(5, "pair_p_range", out["pair_p_max"] - out["pair_p_min"])
    for name, fields, ascending in (
        ("pair_dom_p", ["cnt", "rec", "category"], [False, True, True]),
        ("pair_rec_p", ["rec", "cnt", "category"], [True, False, True]),
    ):
        representative = ranked.sort_values(fields, ascending=ascending).groupby(level=ID_COL).head(1)
        out[name] = representative["p"].droplevel("category")
    repeated = ranked.loc[ranked["cnt"].ge(2), "p"].groupby(level=ID_COL)
    out["pair_rep_p_min"] = repeated.min()
    out["pair_rep_p_mean"] = repeated.mean()
    if extended:
        weighted = pairs[["cnt", "ni_sum"]].mul(p, axis=0)
        means = weighted.groupby(level=ID_COL).sum() / pairs[["cnt", "ni_sum"]].groupby(level=ID_COL).sum()
        out["pair_p_wmean_cnt"] = means["cnt"]
        out["pair_p_wmean_it"] = means["ni_sum"]
        out["pair_diff_rec_min"] = out["pair_rec_p"] - out["pair_p_min"]
        out["pair_diff_dom_min"] = out["pair_dom_p"] - out["pair_p_min"]
        pivots = ranked["p"].unstack("category").reindex(columns=list(_PIVOT_CATEGORIES))
        out = out.join(pivots.rename(columns={name: f"pair_p_{slug}" for name, slug in _PIVOT_CATEGORIES.items()}))
    return out.astype(np.float32)


def _loco_messages(pairs: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Build leave-one-category-out messages without including the recipient's score."""
    p = pd.Series(np.clip(scores, 1e-6, 1.0 - 1e-6), index=pairs.index)
    last = pairs["is_last_primary"].eq(1)
    dominant = pairs["c_is_dom_prim"].eq(1)
    ids = p.index.get_level_values(ID_COL).to_series(index=p.index)
    last_score = p.loc[last].droplevel("category")
    # All rank-one recipients are masked. Other rows receive the first tied category in index order.
    dominant_score = p.loc[dominant].sort_index(level="category").groupby(level=ID_COL, sort=False).first()
    return _leave_one_out_scores(p).add_prefix("msg_other_").assign(
        msg_last_cat_p=ids.map(last_score).mask(last),
        msg_dom_cat_p=ids.map(dominant_score).mask(dominant),
    ).astype(np.float32)


class InFoldCategoryPairTransformer(_CustomerGroupedTreeFeatures):
    """Build customer-level features from six fold-local tree streams."""

    def __init__(
        self, targets_df: pd.DataFrame, orders_df: pd.DataFrame, products_df: pd.DataFrame,
        lag_days: int = LAG_DAYS, n_inner_splits: int = 5, seed: int = 42,
        cache_dir: Path | None = None,
        include_pass2: bool = True, include_extra_families: bool = True,
        n_estimators_override: int | None = None,
    ) -> None:
        self.include_pass2 = include_pass2
        self.include_extra_families = include_extra_families
        orders, _ = prepare_customer_orders(targets_df, orders_df, products_df, lag_days=lag_days)
        vocabulary = pd.Index(products_df["category"].dropna().unique()).sort_values()
        self.pair_table = _pair_features(orders, vocabulary, lag_days)
        super().__init__(
            self.pair_table, n_inner_splits=n_inner_splits, seed=seed, cache_dir=cache_dir,
            cache_version=_CACHE_VERSION, n_estimators_override=n_estimators_override,
            cache_options=(include_pass2, include_extra_families),
        )

    def _build_features(
        self, train_pairs: pd.DataFrame, train: pd.Index, y: np.ndarray, score_pairs: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        train_blocks, score_blocks, first_pass_scores = [], [], []
        first_pass = [("lgb", "")]
        if self.include_extra_families:
            first_pass.extend([("xgb", "px_"), ("cat", "pc_")])
        for family, prefix in first_pass:
            train_p, score_p = self._crossfit(family, train_pairs, train, y, score_pairs, self.seed)
            train_blocks.append(_aggregate_scores(train_pairs, train_p, extended=family == "lgb").add_prefix(prefix))
            score_blocks.append(_aggregate_scores(score_pairs, score_p, extended=family == "lgb").add_prefix(prefix))
            first_pass_scores.append(score_p)

        if self.include_pass2:
            second_pass = [("lgb", "mp_")]
            if self.include_extra_families:
                second_pass.extend([("cat", "mpc_"), ("xgb", "mpx_")])
            score_p1 = np.mean(first_pass_scores, axis=0)
            for (family, prefix), (train_p, score_p) in zip(
                second_pass, self._message_pass(train_pairs, train, y, score_pairs, score_p1, second_pass, _loco_messages),
            ):
                train_blocks.append(_aggregate_scores(train_pairs, train_p, extended=family == "lgb").add_prefix(prefix))
                score_blocks.append(_aggregate_scores(score_pairs, score_p, extended=family == "lgb").add_prefix(prefix))
        return pd.concat(train_blocks, axis=1), pd.concat(score_blocks, axis=1)
