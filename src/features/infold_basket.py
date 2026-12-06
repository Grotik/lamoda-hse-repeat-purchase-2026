"""Customer-grouped, multi-family tree features from basket sequences."""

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


_CACHE_VERSION = "v3"
_SUMMARY_INPUTS = {
    "last_cat_streak_len": "ov_streak", "cat_switch_rate": "ov_sw_rate",
    "c0_eq_c1": "ov_c0_eq_c1", "c1_eq_c2": "ov_c1_eq_c2", "c2_eq_c3": "ov_c2_eq_c3",
}
_INVARIANT_INPUTS = [
    "ov_ncat_before_last3", "ov_n_cats_ge2", "ov_last_cat_cnt", "ov_max_run_at_head",
    "ov_p_div_g", "ov_abs_p45", "ov_n5_2_2_act", "ov_last3_eq3_act",
    "ov_b3_is1_last3_2_act", "ov_wave_on_exact",
]


def _basket_features(orders: pd.DataFrame, vocabulary: pd.Index) -> pd.DataFrame:
    baskets = build_order_baskets(orders)
    sequence = basket_sequence(orders, baskets, "category")
    ids = sequence[ID_COL]
    by_customer = sequence.groupby(ID_COL, sort=False)
    category = sequence["primary"]
    first = sequence["ord"].eq(0)
    last = sequence["rev"].eq(0)
    last_category = ids.map(sequence.loc[last].set_index(ID_COL)["primary"])
    first_category = ids.map(sequence.loc[first].set_index(ID_COL)["primary"])
    prev2_category = by_customer["primary"].shift(2)
    gap = sequence["gap"]
    next_gap = by_customer["gap"].shift(-1)
    overall = overall_cycles(baskets)
    gmed = ids.map(overall["ov_gmed"])
    aov = baskets.groupby(ID_COL, sort=False)["basket_price"].transform("mean")
    n_cat = orders.groupby([ID_COL, "order_id"], sort=False)["category"].nunique()
    basket_keys = pd.MultiIndex.from_frame(sequence[[ID_COL, "order_id"]])
    primary_keys = pd.MultiIndex.from_arrays([ids, category], names=[ID_COL, "category"])
    primary_cycles = primary_category_cycles(sequence)
    cycles = primary_cycles.reindex(primary_keys).set_axis(sequence.index)
    features = pd.DataFrame({
        "ord_idx": sequence["ord"],
        "rev_idx": sequence["rev"],
        "pos_frac": sequence["pos_frac"],
        "is_first": first,
        "is_last": last,
        "dbs": sequence["days_before_scoring"],
        "gap": gap,
        "next_gap": next_gap,
        "gap_to_gmed": gap / gmed.where(gmed.gt(0)),
        "next_gap_to_gmed": next_gap / gmed.where(gmed.gt(0)),
        "gap_eq_gmed": gap.eq(gmed),
        "same_prev": sequence["same_prev"],
        "same_next": by_customer["same_prev"].shift(-1, fill_value=False),
        "same_prev2": category.notna() & category.eq(prev2_category).fillna(False),
        "same_as_last": category.notna() & category.eq(last_category).fillna(False),
        "same_as_first": category.notna() & category.eq(first_category).fillna(False),
        "run_len": sequence["run_len"],
        "n_cats": n_cat.reindex(basket_keys, fill_value=0).to_numpy(),
        "n_items": baskets["basket_items"],
        "spend": baskets["basket_price"],
        "spend_to_aov": baskets["basket_price"] / aov.where(aov.gt(0)),
        "disc": baskets["basket_mean_discount"],
        "loy": baskets["basket_mean_loyalty"],
        "cat_code": vocabulary.get_indexer(category),
        **dict(cycles.items()),
        "ov_nord": ids.map(overall["ov_nord"]),
        "ov_rec": ids.map(overall["ov_rec"]),
        "ov_gmed": gmed,
        "ov_pmed": ids.map(overall["ov_pmed"]),
        "ov_active": ids.map(overall["ov_active"]),
        "ov_ncat": ids.map(orders.groupby(ID_COL, sort=False)["category"].nunique()),
    })
    features.index = pd.MultiIndex.from_arrays([ids, sequence["ord"]], names=[ID_COL, "ord_idx"])
    keep = sequence["rev"].lt(12) | sequence["ord"].lt(2)
    summary = sequence_summary(sequence, overall.index)
    deep = deep_sequence_features(sequence, overall, primary_cycles)
    last3 = sequence.loc[sequence["rev"].lt(3)].groupby(ID_COL)["primary"].nunique().reindex(overall.index, fill_value=0)
    invariants = sequence_invariants(
        sequence, overall, deep["ov_ncat_first2"], last3,
        primary_cycles["pcnt"].rename_axis(index={"category": "primary"}),
    )
    context = summary[list(_SUMMARY_INPUTS)].rename(columns=_SUMMARY_INPUTS).join([
        deep[["ov_eb3", "ov_fb0"]], last3.rename("ov_ncat_last3"),
        deep[["ov_ncat_first2"]], invariants[_INVARIANT_INPUTS],
    ])
    return features.loc[keep.to_numpy()].join(context, on=ID_COL).astype(np.float32)


def _basket_lobo_messages(rows: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Pool other scored baskets and use immediate chronological neighbors where available."""
    p = pd.Series(np.clip(scores, 1e-6, 1 - 1e-6), index=rows.index)
    first, last = rows["is_first"].eq(1), rows["is_last"].eq(1)
    ids = p.index.get_level_values(ID_COL).to_series(index=p.index)
    ordered = p.sort_index()
    positions = ordered.index.get_level_values("ord_idx").to_series(index=ordered.index)
    by_customer = ordered.groupby(level=ID_COL, sort=False)
    pos_by_customer = positions.groupby(level=ID_COL, sort=False)
    # There can be an unscored gap between the first two and last twelve baskets.
    prev = by_customer.shift().where(pos_by_customer.diff().eq(1))
    following = by_customer.shift(-1).where(pos_by_customer.diff(-1).eq(-1))
    return _leave_one_out_scores(p).drop(columns="z_sum").add_prefix("bmsg_other_").assign(
        bmsg_prev_p=prev,
        bmsg_next_p=following,
        bmsg_first_p=ids.map(p.loc[first].droplevel("ord_idx")).mask(first),
        bmsg_last_p=ids.map(p.loc[last].droplevel("ord_idx")).mask(last),
    ).astype(np.float32)


def _aggregate_basket_scores(baskets: pd.DataFrame, scores: np.ndarray, extended: bool = True) -> pd.DataFrame:
    p = np.clip(scores, 1e-6, 1 - 1e-6)
    ranked = baskets[["rev_idx", "pos_frac", "is_first"]].assign(
        p=p, z=np.log(p) - np.log1p(-p),
    )
    grouped = ranked.groupby(level=ID_COL, sort=False)
    out = grouped.agg(
        ord_p_min=("p", "min"), ord_p_max=("p", "max"), ord_p_mean=("p", "mean"),
        ord_p_std=("p", "std"), ord_z_mean=("z", "mean"), ord_z_min=("z", "min"), ord_z_max=("z", "max"),
    )
    out["ord_p_std"] = out["ord_p_std"].fillna(0)
    out.insert(4, "ord_p_range", out["ord_p_max"] - out["ord_p_min"])
    tail_size = 5 if extended else 2
    recent = ranked.loc[ranked["rev_idx"].lt(tail_size)].reset_index().pivot(index=ID_COL, columns="rev_idx", values="p")
    recent = recent.reindex(columns=range(tail_size)).set_axis([f"ord_p_rev{i}" for i in range(tail_size)], axis=1)
    out = out.join(recent)
    if extended:
        out["ord_p_first"] = ranked.loc[ranked["is_first"].eq(1), "p"].droplevel("ord_idx")
        first_half = ranked["pos_frac"].le(0.5)
        out["ord_p_fh_mean"] = ranked.loc[first_half, "p"].groupby(level=ID_COL).mean()
        out["ord_p_sh_mean"] = ranked.loc[~first_half, "p"].groupby(level=ID_COL).mean()
        out["ord_p_half_diff"] = out["ord_p_fh_mean"] - out["ord_p_sh_mean"]
    return out.astype(np.float32)


class InFoldBasketSequenceTransformer(_CustomerGroupedTreeFeatures):
    """Learn basket scores inside the outer fold and aggregate by customer."""

    def __init__(
        self, targets_df: pd.DataFrame, orders_df: pd.DataFrame, products_df: pd.DataFrame,
        lag_days: int = LAG_DAYS, n_inner_splits: int = 5, seed: int = 42,
        cache_dir: Path | None = None, n_estimators_override: int | None = None,
        include_pass2: bool = True, include_extra_families: bool = True,
    ) -> None:
        self.include_pass2 = include_pass2
        self.include_extra_families = include_extra_families
        orders, _ = prepare_customer_orders(targets_df, orders_df, products_df, lag_days=lag_days)
        vocabulary = pd.Index(products_df["category"].dropna().unique()).sort_values()
        self.basket_table = _basket_features(orders, vocabulary)
        super().__init__(
            self.basket_table, n_inner_splits=n_inner_splits, seed=seed, cache_dir=cache_dir,
            cache_version=_CACHE_VERSION, n_estimators_override=n_estimators_override,
            cache_options=(include_pass2, include_extra_families),
            customer_weighted=True,
        )

    def _build_features(
        self, train_rows: pd.DataFrame, train: pd.Index, y: np.ndarray, score_rows: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        fitted, scored = self._crossfit("lgb", train_rows, train, y, score_rows, self.seed)
        train_blocks = [_aggregate_basket_scores(train_rows, fitted)]
        score_blocks = [_aggregate_basket_scores(score_rows, scored)]
        if self.include_pass2:
            streams = [("lgb", "mp_")]
            if self.include_extra_families:
                streams.extend([("cat", "mpc_"), ("xgb", "mpx_")])
            predictions = self._message_pass(train_rows, train, y, score_rows, scored, streams, _basket_lobo_messages)
            for (family, prefix), (train_p, score_p) in zip(streams, predictions):
                train_blocks.append(_aggregate_basket_scores(train_rows, train_p, extended=family == "lgb").add_prefix(prefix))
                score_blocks.append(_aggregate_basket_scores(score_rows, score_p, extended=family == "lgb").add_prefix(prefix))
        return pd.concat(train_blocks, axis=1), pd.concat(score_blocks, axis=1)
