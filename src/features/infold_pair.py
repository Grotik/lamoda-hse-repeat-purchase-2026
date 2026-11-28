"""Customer-grouped, fold-local LightGBM scores for category histories."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from src.config import ID_COL, LAG_DAYS
from src.data import prepare_customer_orders
from src.features.base import build_order_baskets
from src.features.cat_seq import basket_sequence, overall_cycles, sequence_summary


_PAIR_KEYS = [ID_COL, "category"]
_CACHE_VERSION = "v2"
_PIVOT_CATEGORIES = {
    "CLOTHES": "cl",
    "FOOTWEAR": "fw",
    "ACCESSORIES": "ac",
    "PERFUME & BEAUTY": "pb",
    "HOME": "hm",
}
_MODEL_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_estimators": 1500,
    "n_jobs": 6,
    "verbose": -1,
}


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
    overall = overall.join(context)
    primary = sequence.loc[sequence["primary"].notna()].rename(columns={"primary": "category"})
    rev = primary["rev"]
    primary_stats = primary.assign(
        last3=rev.lt(3), last4=rev.lt(4), last5=rev.lt(5), last=rev.eq(0),
        end_streak=primary["run_len"].where(rev.eq(0), 0),
    ).groupby(_PAIR_KEYS, observed=True).agg(
        c_prim_cnt=("rev", "size"), c_n_since_last=("rev", "min"),
        c_prim_last3=("last3", "sum"), c_prim_last4=("last4", "sum"),
        c_prim_last5=("last5", "sum"), c_max_run=("run_len", "max"),
        is_last_primary=("last", "max"), c_end_streak=("end_streak", "max"),
    ).astype(np.float32)
    primary_stats = primary_stats.reindex(stats.index)
    primary_counts = primary_stats.columns.drop("c_n_since_last")
    primary_stats[primary_counts] = primary_stats[primary_counts].fillna(0)
    stats = stats.join(primary_stats)
    stats = stats.join(overall, on=ID_COL)
    totals = stats.groupby(level=ID_COL)[["ni_sum", "sp_sum"]].transform("sum")
    return stats.assign(
        cnt_share=stats["cnt"] / stats["ov_nord"],
        item_share=stats["ni_sum"] / totals["ni_sum"],
        spend_share=stats["sp_sum"] / totals["sp_sum"].where(totals["sp_sum"].ne(0)),
        cnt_eq_nord=stats["cnt"].eq(stats["ov_nord"]),
        rec_diff=stats["rec"] - stats["ov_rec"],
        pmed_minus_ov=stats["pmed"] - stats["ov_pmed"],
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
    z = np.log(p) - np.log1p(-p)
    by_customer = p.groupby(level=ID_COL, sort=False)
    count = by_customer.transform("size")
    other_count = count.sub(1).where(count.gt(1))
    low, high = by_customer.transform("min"), by_customer.transform("max")
    ranks = by_customer.rank(method="first")
    second_min = p.where(ranks.eq(2)).groupby(level=ID_COL, sort=False).transform("max")
    second_max = p.where(ranks.eq(count.sub(1))).groupby(level=ID_COL, sort=False).transform("max")
    other_z = z.groupby(level=ID_COL, sort=False).transform("sum") - z
    return pd.DataFrame({
        "msg_other_p_min": low.where(p.ne(low), second_min),
        "msg_other_p_max": high.where(p.ne(high), second_max),
        "msg_other_p_mean": (by_customer.transform("sum") - p) / other_count,
        "msg_other_z_mean": other_z / other_count,
        "msg_other_z_sum": other_z,
    }, index=pairs.index).astype(np.float32)


class InFoldCategoryPairTransformer:
    """Build customer-level features from four fold-local tree streams."""

    def __init__(
        self, targets_df: pd.DataFrame, orders_df: pd.DataFrame, products_df: pd.DataFrame,
        lag_days: int = LAG_DAYS, n_inner_splits: int = 5, seed: int = 42,
        cache_dir: Path | None = None,
        include_pass2: bool = True, include_extra_families: bool = True,
        n_estimators_override: int | None = None,
    ) -> None:
        self.n_inner_splits = n_inner_splits
        self.seed = seed
        self.cache_dir = cache_dir
        self.include_pass2 = include_pass2
        self.include_extra_families = include_extra_families
        self.n_estimators_override = n_estimators_override
        orders, _ = prepare_customer_orders(targets_df, orders_df, products_df, lag_days=lag_days)
        vocabulary = pd.Index(products_df["category"].dropna().unique()).sort_values()
        self.pair_table = _pair_features(orders, vocabulary, lag_days)
        self._pair_ids = self.pair_table.index.get_level_values(ID_COL)
        if cache_dir is not None:
            data_hash = pd.util.hash_pandas_object(self.pair_table, index=True).to_numpy().tobytes()
            self._data_version = hashlib.sha256(data_hash).hexdigest()

    def build_fold(
        self, train_ids: pd.Index | pd.Series, y_train: np.ndarray, *score_ids: pd.Index | pd.Series,
    ) -> tuple[pd.DataFrame, ...]:
        train = pd.Index(train_ids, name=ID_COL)
        score = tuple(pd.Index(ids, name=ID_COL) for ids in score_ids)
        y = np.asarray(y_train)
        if train.has_duplicates or y.shape != (len(train),) or not np.isin(y, [0, 1]).all():
            raise ValueError("Pair features require unique training customers and aligned binary labels.")
        if any(not train.intersection(ids).empty for ids in score):
            raise ValueError("Pair scoring customers must be disjoint from training customers.")
        y = y.astype(np.int8)
        cache_path = None
        if self.cache_dir is not None:
            config = (
                _CACHE_VERSION, self._data_version, self.seed, self.n_inner_splits,
                self.include_pass2, self.include_extra_families, self.n_estimators_override,
                _MODEL_PARAMS,
            )
            key = json.dumps((config, train.tolist(), y.tolist(), [ids.tolist() for ids in score]))
            cache_path = self.cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.parquet"
            if cache_path.exists():
                cached = pd.read_parquet(cache_path)
                endpoints = np.cumsum([0, len(train), *(len(ids) for ids in score)])
                return tuple(cached.iloc[a:b].copy() for a, b in zip(endpoints[:-1], endpoints[1:]))

        train_pairs = self.pair_table.loc[self._pair_ids.isin(train)]
        score_customers = score[0].append(score[1:]) if score else pd.Index([])
        score_pairs = self.pair_table.loc[self._pair_ids.isin(score_customers)]
        train_p1, score_p1 = self._crossfit("lgb", train_pairs, train, y, score_pairs, self.seed)
        train_blocks = [_aggregate_scores(train_pairs, train_p1, extended=True)]
        score_blocks = [_aggregate_scores(score_pairs, score_p1, extended=True)]
        if self.include_pass2:
            train_p2, score_p2 = self._message_pass(train_pairs, train, y, score_pairs, score_p1)
            train_blocks.append(_aggregate_scores(train_pairs, train_p2).add_prefix("mp_"))
            score_blocks.append(_aggregate_scores(score_pairs, score_p2).add_prefix("mp_"))
        if self.include_extra_families:
            for family, prefix in (("xgb", "px_"), ("cat", "pc_")):
                train_p, score_p = self._crossfit(family, train_pairs, train, y, score_pairs, self.seed)
                train_blocks.append(_aggregate_scores(train_pairs, train_p).add_prefix(prefix))
                score_blocks.append(_aggregate_scores(score_pairs, score_p).add_prefix(prefix))
        scored = pd.concat(score_blocks, axis=1)
        result = (pd.concat(train_blocks, axis=1).reindex(train), *(scored.reindex(ids) for ids in score))
        if cache_path is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.cache_dir, suffix=".parquet.tmp", delete=False) as file:
                pending = Path(file.name)
            try:
                pd.concat(result).to_parquet(pending)
                pending.replace(cache_path)
            finally:
                pending.unlink(missing_ok=True)
        return result

    def _folds(self, train: pd.Index, y: np.ndarray, seed: int):
        return StratifiedKFold(n_splits=self.n_inner_splits, shuffle=True, random_state=seed).split(train, y)

    def _crossfit(
        self, family: str, train_pairs: pd.DataFrame, train: pd.Index, y: np.ndarray,
        score_pairs: pd.DataFrame, seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        ids = train_pairs.index.get_level_values(ID_COL)
        inner_oof = np.empty(len(train_pairs), dtype=np.float64)
        score_sum = np.zeros(len(score_pairs), dtype=np.float64)
        for k, (tr, va) in enumerate(self._folds(train, y, seed)):
            held = ids.isin(train[va])
            valid = train_pairs.loc[held]
            prediction = self._predict_partition(
                family, train_pairs.loc[~held], train[tr], y[tr],
                pd.concat([valid, score_pairs]), seed + k,
            )
            inner_oof[held] = prediction[:len(valid)]
            score_sum += prediction[len(valid):]
        return inner_oof, score_sum / self.n_inner_splits

    def _message_pass(
        self, train_pairs: pd.DataFrame, train: pd.Index, y: np.ndarray,
        score_pairs: pd.DataFrame, score_p1: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        seed = self.seed + 1000
        ids = train_pairs.index.get_level_values(ID_COL)
        score = score_pairs.join(_loco_messages(score_pairs, score_p1))
        oof = np.empty(len(train_pairs), dtype=np.float64)
        score_sum = np.zeros(len(score), dtype=np.float64)
        for k, (tr, va) in enumerate(self._folds(train, y, seed)):
            held = ids.isin(train[va])
            fit, valid = train_pairs.loc[~held], train_pairs.loc[held]
            # Rebuild the first-pass messages within this split, including its training rows.
            # A global first-pass OOF vector would carry held-out customer labels into those rows.
            fit_p1, valid_p1 = self._crossfit("lgb", fit, train[tr], y[tr], valid, self.seed)
            fit = fit.join(_loco_messages(fit, fit_p1))
            valid = valid.join(_loco_messages(valid, valid_p1))
            prediction = self._predict_partition(
                "lgb", fit, train[tr], y[tr], pd.concat([valid, score]), seed + k,
            )
            oof[held] = prediction[:len(valid)]
            score_sum += prediction[len(valid):]
        return oof, score_sum / self.n_inner_splits

    def _predict_partition(
        self, family: str, pairs: pd.DataFrame, ids: pd.Index, labels: np.ndarray,
        predict: pd.DataFrame, seed: int,
    ) -> np.ndarray:
        positions = ids.get_indexer(pairs.index.get_level_values(ID_COL))
        fitting = np.ones(len(ids), dtype=bool)
        # Iteration selection uses a customer subset of the allowed training split.
        if len(ids) >= 5 and np.bincount(labels, minlength=2).min() >= 2:
            split = StratifiedShuffleSplit(
                n_splits=1, test_size=max(2, int(np.ceil(len(ids) / 8))), random_state=seed,
            )
            _, stop = next(split.split(ids, labels))
            fitting[stop] = False
        fit_rows = fitting[positions]
        return self._predict_inner(
            family, pairs.loc[fit_rows], labels[positions[fit_rows]],
            pairs.loc[~fit_rows], labels[positions[~fit_rows]], predict, seed, float(labels.mean()),
        )

    def _predict_inner(
        self, family: str, X_train: pd.DataFrame, y_train: np.ndarray,
        X_stop: pd.DataFrame, y_stop: np.ndarray, X_score: pd.DataFrame, seed: int, prior: float,
    ) -> np.ndarray:
        if not len(X_score):
            return np.empty(0)
        if np.unique(y_train).size < 2:
            p = float(y_train.mean()) if len(y_train) else prior
            return np.full(len(X_score), p)
        stop = len(X_stop) > 0
        if family == "lgb":
            import lightgbm as lgb

            params = {**_MODEL_PARAMS}
            if self.n_estimators_override is not None:
                params["n_estimators"] = self.n_estimators_override
            model = lgb.LGBMClassifier(**params, random_state=seed)
            fit_options = (
                {"eval_set": [(X_stop, y_stop)], "callbacks": [lgb.early_stopping(80, verbose=False)]}
                if stop else {}
            )
        elif family == "xgb":
            from xgboost import XGBClassifier

            model = XGBClassifier(
                tree_method="hist", max_depth=6, min_child_weight=30, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                n_estimators=self.n_estimators_override or 2000, early_stopping_rounds=80 if stop else None,
                random_state=seed, n_jobs=6,
            )
            fit_options = {"eval_set": [(X_stop, y_stop)], "verbose": False} if stop else {}
        else:
            from catboost import CatBoostClassifier

            model = CatBoostClassifier(
                depth=6, iterations=self.n_estimators_override or 2000, learning_rate=0.05,
                l2_leaf_reg=5.0, early_stopping_rounds=80, thread_count=6,
                allow_writing_files=False, verbose=False, random_seed=seed,
            )
            fit_options = {"eval_set": (X_stop, y_stop), "use_best_model": True} if stop else {}
        model.fit(X_train, y_train, **fit_options)
        return model.predict_proba(X_score)[:, 1].astype(np.float64)
