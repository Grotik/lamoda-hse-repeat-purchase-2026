"""Customer-grouped LightGBM features from individual basket sequences."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ID_COL, LAG_DAYS
from src.data import prepare_customer_orders
from src.features._infold_trees import _CustomerGroupedTreeFeatures
from src.features.base import build_order_baskets
from src.features.cat_seq import basket_sequence, overall_cycles, primary_category_cycles


_CACHE_VERSION = "v1"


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
    cycles = primary_category_cycles(sequence).reindex(primary_keys).set_axis(sequence.index)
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
    return features.loc[keep.to_numpy()].astype(np.float32)


def _aggregate_basket_scores(baskets: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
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
    recent = ranked.loc[ranked["rev_idx"].lt(5)].reset_index().pivot(index=ID_COL, columns="rev_idx", values="p")
    recent = recent.reindex(columns=range(5)).set_axis([f"ord_p_rev{i}" for i in range(5)], axis=1)
    out = out.join(recent)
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
    ) -> None:
        orders, _ = prepare_customer_orders(targets_df, orders_df, products_df, lag_days=lag_days)
        vocabulary = pd.Index(products_df["category"].dropna().unique()).sort_values()
        self.basket_table = _basket_features(orders, vocabulary)
        super().__init__(
            self.basket_table, n_inner_splits=n_inner_splits, seed=seed, cache_dir=cache_dir,
            cache_version=_CACHE_VERSION, n_estimators_override=n_estimators_override,
        )

    def _build_features(
        self, train_rows: pd.DataFrame, train: pd.Index, y: np.ndarray, score_rows: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        fitted, scored = self._crossfit("lgb", train_rows, train, y, score_rows, self.seed)
        return _aggregate_basket_scores(train_rows, fitted), _aggregate_basket_scores(score_rows, scored)
