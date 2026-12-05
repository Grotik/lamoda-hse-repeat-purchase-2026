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
    sequence = baskets[[*keys, "order_date", "days_before_scoring"]].merge(
        primary[[*keys, column]].rename(columns={column: "primary"}), on=keys, how="left",
    )
    ids = sequence[ID_COL]
    label = sequence["primary"]
    previous = label.groupby(ids, sort=False).shift()
    equal = label.eq(previous).fillna(False)
    run = (~equal).groupby(ids, sort=False).cumsum()
    by_customer = sequence.groupby(ID_COL, sort=False)
    ordinal = by_customer.cumcount()
    count = by_customer["order_id"].transform("size")
    return sequence.assign(
        ord=ordinal,
        rev=count - ordinal - 1,
        pos_frac=ordinal / (count - 1).clip(lower=1),
        first_half=ordinal.lt(count / 2),
        gap=pd.to_datetime(sequence["order_date"]).groupby(ids, sort=False).diff().dt.days,
        same_prev=equal,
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


def primary_category_cycles(sequence: pd.DataFrame) -> pd.DataFrame:
    """Calculate cycles using only baskets whose primary category matches."""
    primary = sequence.loc[sequence["primary"].notna()].rename(columns={"primary": "category"})
    keys = [ID_COL, "category"]
    gap = pd.to_datetime(primary["order_date"]).groupby(
        [primary[ID_COL], primary["category"]], sort=False, observed=True,
    ).diff().dt.days
    stats = primary.assign(primary_gap=gap).groupby(keys, observed=True).agg(
        pcnt=("ord", "size"),
        c_prim_rec=("days_before_scoring", "min"),
        c_prim_gmed=("primary_gap", "median"),
    )
    phase = stats["c_prim_gmed"] - stats["c_prim_rec"]
    zone = _in_zone(phase)
    return stats.assign(
        c_prim_pmed=phase,
        c_prim_in_z15=zone,
        c_prim_in_core=phase.gt(20) & phase.le(70),
        c_prim_in_deadlag=zone & (phase.le(0) | phase.ge(90)),
    )


def deep_sequence_features(
    seq: pd.DataFrame, overall: pd.DataFrame, primary_cycles: pd.DataFrame,
) -> pd.DataFrame:
    """Sequence positions, gap geometry, and cycles for T17 customer features."""
    customers = overall.index
    ids = seq[ID_COL]
    switches = {}
    for pos, limit, prefix in (("rev", 7, "eb"), ("ord", 5, "fb")):
        rows = seq.loc[seq[pos].lt(limit)].set_index([ID_COL, pos])
        same = rows["same_prev"].unstack().reindex(index=customers, columns=range(limit), fill_value=False)
        offsets = range(3, 7) if pos == "rev" else range(1, 5)
        for offset in offsets:
            name = offset if pos == "rev" else offset - 1
            switches[f"ov_{prefix}{name}"] = same[offset].eq(True).fillna(False)
    recent = (
        seq.loc[seq["rev"].lt(5)].set_index([ID_COL, "rev"])["primary"]
        .unstack().reindex(index=customers, columns=range(5))
    )
    switches.update({
        f"ov_c{i}_eq_c{j}": recent[i].notna() & recent[i].eq(recent[j]).fillna(False)
        for i, j in ((0, 3), (0, 4), (1, 3), (1, 4), (2, 4))
    })
    first = seq.loc[seq["ord"].eq(0)].set_index(ID_COL)["primary"].reindex(customers)
    switches["ov_f0_eq_c0"] = first.notna() & first.eq(recent[0]).fillna(False)

    by_customer = seq.groupby(ID_COL, sort=False)
    known_runs = seq.loc[seq["primary"].notna()].drop_duplicates([ID_COL, "run_id"])
    penultimate = known_runs.groupby(ID_COL).nth(-2).set_index(ID_COL)["run_len"]
    first_half = seq["first_half"]
    within_half = first_half.eq(by_customer["first_half"].shift())
    same = seq["same_prev"].where(seq["ord"].gt(0) & within_half)
    same_fh = same.where(first_half).groupby(ids, sort=False).mean()
    same_sh = same.where(~first_half).groupby(ids, sort=False).mean()
    diversity = {
        f"ov_ncat_{window}": seq.loc[seq[pos].lt(size)].groupby(ID_COL)["primary"]
        .nunique().reindex(customers, fill_value=0)
        for window, pos, size in (("last4", "rev", 4), ("first2", "ord", 2), ("first3", "ord", 3), ("first4", "ord", 4))
    }
    run_features = {
        "ov_head_run": known_runs.loc[known_runs["run_id"].eq(1)].set_index(ID_COL)["run_len"].reindex(customers, fill_value=0),
        "ov_second_run": known_runs.loc[known_runs["run_id"].eq(2)].set_index(ID_COL)["run_len"].reindex(customers, fill_value=0),
        "ov_prev_tail_run": penultimate.reindex(customers, fill_value=0),
        "ov_same_fh": same_fh,
        "ov_same_sh": same_sh,
        "ov_same_half_diff": same_fh - same_sh,
    }

    # The most recent observed gap wins a tie in distance to the median.
    distance = seq["gap"].sub(ids.map(overall["ov_gmed"])).abs()
    mid_gap = (
        seq.loc[distance.notna()].assign(distance=distance)
        .sort_values(["distance", "rev"], ascending=True).drop_duplicates(ID_COL).set_index(ID_COL)
    )
    first_gap = seq.loc[seq["ord"].eq(1)].set_index(ID_COL)["gap"]
    last_gap = seq.loc[seq["rev"].eq(0)].set_index(ID_COL)["gap"]
    days = seq.assign(day=pd.to_datetime(seq["order_date"]).dt.normalize()).drop_duplicates([ID_COL, "day"])
    unique_gaps = days.groupby(ID_COL, sort=False)["day"].diff().dt.days
    ugmed = unique_gaps.groupby(days[ID_COL], sort=False).median().reindex(customers)
    upmed = ugmed - overall["ov_rec"]
    phase = overall["ov_pmed"]
    timing = {
        "ov_mid_gap_same": mid_gap["same_prev"], "ov_mid_gap_rev": mid_gap["rev"], "ov_mid_gap_ord": mid_gap["ord"],
        "ov_g_first": first_gap, "ov_g_ratio_lf": last_gap / first_gap.where(first_gap.gt(0)),
        "ov_ugmed": ugmed, "ov_upmed": upmed, "ov_ugmed_ge14": ugmed.ge(14),
        "ov_u_active": ugmed.ge(14) & _in_zone(upmed),
        "ov_pmed_le_m15": phase.le(-15), "ov_pmed_ge_105": phase.ge(105),
        "ov_pmed_in_100_105": phase.ge(100) & phase.lt(105),
        "ov_pmed_in_m15_m12": phase.gt(-15) & phase.le(-12),
    }

    repeated = primary_cycles.loc[primary_cycles["pcnt"].ge(2)]
    aggregates = repeated.assign(
        active=repeated["c_prim_gmed"].ge(14) & repeated["c_prim_in_z15"],
    ).groupby(level=ID_COL).agg(
        prim_n_rep=("pcnt", "size"), prim_cnt_act=("active", "sum"),
        prim_cnt_core=("c_prim_in_core", "sum"), prim_cnt_deadlag=("c_prim_in_deadlag", "sum"),
        prim_min_pmed=("c_prim_pmed", "min"), prim_max_pmed=("c_prim_pmed", "max"),
    )
    counts = ["prim_n_rep", "prim_cnt_act", "prim_cnt_core", "prim_cnt_deadlag"]
    aggregates = aggregates.reindex(customers)
    aggregates[counts] = aggregates[counts].fillna(0)
    return pd.DataFrame({**switches, **diversity, **run_features, **timing, **dict(aggregates.items())}, index=customers)


def sequence_invariants(
    seq: pd.DataFrame, overall: pd.DataFrame, first2: pd.Series, last3: pd.Series,
    category_counts: pd.Series,
) -> pd.DataFrame:
    """Measure primary-category diversity, counts, and run and cycle positions."""
    customers = overall.index
    diversity = {
        f"ov_ncat_{name}": seq.loc[mask].groupby(ID_COL)["primary"].nunique().reindex(customers, fill_value=0)
        for name, mask in (
            ("last2", seq["rev"].lt(2)),
            ("before_last3", seq["rev"].ge(3)),
            ("before_last2", seq["rev"].ge(2)),
            ("mid", seq["ord"].ge(1) & seq["rev"].ge(1)),
        )
    }

    ordered_counts = category_counts.sort_index(level=1).sort_values(ascending=False, kind="stable")
    by_customer = ordered_counts.groupby(level=ID_COL, sort=False)
    dominant = ordered_counts.reset_index().drop_duplicates(ID_COL).set_index(ID_COL)["primary"]
    first = seq.loc[seq["ord"].eq(0)].set_index(ID_COL)["primary"].reindex(customers)
    last = seq.loc[seq["rev"].eq(0)].set_index(ID_COL).reindex(customers)

    def endpoint_count(labels: pd.Series) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([customers, labels], names=category_counts.index.names)
        return category_counts.reindex(keys, fill_value=0).to_numpy()

    partition = {
        "ov_n_cats_ge2": category_counts.ge(2).groupby(level=ID_COL).sum().reindex(customers, fill_value=0),
        "ov_n_cats_ge3": category_counts.ge(3).groupby(level=ID_COL).sum().reindex(customers, fill_value=0),
        "ov_dom_cat_cnt": by_customer.first().reindex(customers, fill_value=0),
        "ov_second_cat_cnt": ordered_counts.loc[by_customer.cumcount().eq(1)].droplevel("primary")
        .reindex(customers, fill_value=0),
        "ov_min_cat_cnt": by_customer.min().reindex(customers, fill_value=0),
        "ov_last_cat_cnt": endpoint_count(last["primary"]),
        "ov_first_cat_cnt": endpoint_count(first),
        "ov_first_is_dom": first.notna() & first.eq(dominant.reindex(customers)).fillna(False),
    }

    # Run ends are in chronological order. The smallest rev wins a length tie.
    longest = (
        seq.loc[seq["primary"].notna()].drop_duplicates([ID_COL, "run_id"], keep="last")
        .sort_values(["run_len", "rev"], ascending=[False, True])
        .drop_duplicates(ID_COL).set_index(ID_COL)
    )
    phase = overall["ov_pmed"]
    median = overall["ov_gmed"]
    active = median.ge(14) & _in_zone(phase)
    orders = overall["ov_nord"]
    return pd.DataFrame({
        **diversity,
        **partition,
        "ov_max_run_at_head": longest["ord"].eq(longest["run_len"] - 1).reindex(customers, fill_value=False),
        "ov_max_run_dist_tail": longest["rev"].reindex(customers, fill_value=0),
        "ov_p_div_g": phase / median.clip(lower=1.0),
        "ov_abs_p45": (phase - 45.0).abs(),
        "ov_n5_2_2_act": overall["ov_nord"].eq(5) & first2.eq(2) & last3.eq(2) & active,
        "ov_last3_eq3_act": last3.eq(3) & active,
        "ov_b3_is1_last3_2_act": diversity["ov_ncat_before_last3"].eq(1) & last3.eq(2) & active,
        "ov_wave_on_exact": orders.isin([2, 3]) | partition["ov_dom_cat_cnt"].eq(orders)
        | (orders.ge(5) & last["run_len"].ge(3)),
        "ov_n4_multi_act": orders.eq(4) & partition["ov_dom_cat_cnt"].lt(4) & active,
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
        )
        dominant = (
            by_category.reset_index().sort_values(["count", "primary"], ascending=[False, True])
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
        deep = deep_sequence_features(seq, overall, primary_category_cycles(seq))
        invariants = sequence_invariants(seq, overall, deep["ov_ncat_first2"], ncat["ncat_last3"], by_category["count"])
        return pd.concat([cliff, sequences, brand_features, deep, invariants], axis=1, verify_integrity=True).astype(np.float32)
