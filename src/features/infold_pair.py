"""Customer-grouped, fold-local LightGBM scores for category histories."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import ID_COL, LAG_DAYS
from src.data import prepare_customer_orders
from src.features.base import build_order_baskets


_PAIR_KEYS = [ID_COL, "category"]
_CACHE_VERSION = "v1"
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
    events = items.drop_duplicates([*_PAIR_KEYS, "order_id"]).sort_values(["order_date", "order_id"])
    events = events.assign(order_day=events["order_date"].dt.normalize())
    groups = events.groupby(_PAIR_KEYS, sort=False, observed=True)
    gaps = events["order_date"].sub(groups["order_date"].shift()).dt.days
    gap365 = gaps.where(groups["days_before_cutoff"].shift().le(365))
    stats = events.assign(gap=gaps, gap365=gap365).groupby(_PAIR_KEYS, observed=True).agg(
        cnt=("order_id", "size"),
        ucnt=("order_day", "nunique"),
        rec=("days_before_scoring", "min"),
        first=("days_before_scoring", "max"),
        gmed=("gap", "median"),
        gmean=("gap", "mean"),
        gstd=("gap", "std"),
        glast=("gap", "last"),
        g365=("gap365", "median"),
    )
    spending = items.groupby(_PAIR_KEYS, observed=True).agg(
        sp_sum=("paid_price", "sum"), ni_sum=("order_id", "size")
    )
    dates = events.drop_duplicates([*_PAIR_KEYS, "order_day"])
    date_gaps = dates.groupby(_PAIR_KEYS, sort=False, observed=True)["order_day"].diff().dt.days
    date_median = date_gaps.groupby([dates[ID_COL], dates["category"]], observed=True).median()
    stats = stats.join(spending).assign(ugmed=date_median)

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
    )

    baskets = build_order_baskets(orders)
    by_customer = baskets.groupby(ID_COL, sort=False)
    order_dates = pd.to_datetime(baskets["order_date"])
    overall_gaps = order_dates.groupby(baskets[ID_COL], sort=False).diff().dt.days
    overall_rec = by_customer["days_before_scoring"].min()
    overall = pd.DataFrame({
        "ov_nord": by_customer.size(),
        "ov_ncat": stats.groupby(level=ID_COL).size(),
        "ov_rec": overall_rec,
        "ov_pmed": overall_gaps.groupby(baskets[ID_COL], sort=False).median() - overall_rec,
    })
    stats = stats.join(overall, on=ID_COL)
    return stats.assign(
        cnt_share=stats["cnt"] / stats["ov_nord"],
        rec_diff=stats["rec"] - stats["ov_rec"],
    ).astype(np.float32)


def _aggregate_scores(pairs: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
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
    return out.astype(np.float32)


class InFoldCategoryPairTransformer:
    """Build 16 customer-level features from pair scores within each outer fold."""

    def __init__(
        self, targets_df: pd.DataFrame, orders_df: pd.DataFrame, products_df: pd.DataFrame,
        lag_days: int = LAG_DAYS, n_inner_splits: int = 5, seed: int = 42,
        cache_dir: Path | None = None,
    ) -> None:
        self.n_inner_splits = n_inner_splits
        self.seed = seed
        self.cache_dir = cache_dir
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
        y = y.astype(np.int8)
        cache_path = None
        if self.cache_dir is not None:
            config = (_CACHE_VERSION, self._data_version, self.seed, self.n_inner_splits)
            key = json.dumps((config, train.tolist(), y.tolist(), [ids.tolist() for ids in score]))
            cache_path = self.cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.parquet"
            if cache_path.exists():
                cached = pd.read_parquet(cache_path)
                endpoints = np.cumsum([0, len(train), *(len(ids) for ids in score)])
                return tuple(cached.iloc[a:b].copy() for a, b in zip(endpoints[:-1], endpoints[1:]))

        pair_positions = train.get_indexer(self._pair_ids)
        in_train = pair_positions >= 0
        train_pairs = self.pair_table.loc[in_train]
        pair_positions = pair_positions[in_train]
        score_customers = score[0].append(score[1:]) if score else pd.Index([])
        score_pairs = self.pair_table.loc[self._pair_ids.isin(score_customers)]
        inner_oof = np.empty(len(train_pairs), dtype=np.float64)
        score_sum = np.zeros(len(score_pairs), dtype=np.float64)
        folds = StratifiedKFold(n_splits=self.n_inner_splits, shuffle=True, random_state=self.seed)

        for k, (tr, va) in enumerate(folds.split(train, y)):
            allowed = np.zeros(len(train), dtype=bool)
            allowed[tr] = True
            fit_rows = allowed[pair_positions]
            held_rows = ~fit_rows
            # All category rows of each customer move together, including for early stopping.
            held, scored = self._predict_inner(
                train_pairs.loc[fit_rows], y[pair_positions[fit_rows]],
                train_pairs.loc[held_rows], y[pair_positions[held_rows]],
                score_pairs, self.seed + k, float(y[tr].mean()),
            )
            inner_oof[held_rows] = held
            score_sum += scored

        scored = _aggregate_scores(score_pairs, score_sum / self.n_inner_splits)
        result = (
            _aggregate_scores(train_pairs, inner_oof).reindex(train),
            *(scored.reindex(ids) for ids in score),
        )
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

    @staticmethod
    def _predict_inner(
        X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray,
        X_score: pd.DataFrame, seed: int, prior: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        import lightgbm as lgb

        if np.unique(y_train).size < 2:
            p = float(y_train.mean()) if len(y_train) else prior
            return np.full(len(X_val), p), np.full(len(X_score), p)
        model = lgb.LGBMClassifier(**_MODEL_PARAMS, random_state=seed)
        if len(X_val):
            model.fit(
                X_train, y_train, eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )
        else:
            model.fit(X_train, y_train)
        return tuple(
            model.predict_proba(rows)[:, 1] if len(rows) else np.empty(0) for rows in (X_val, X_score)
        )
