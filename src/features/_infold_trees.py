"""Shared customer-grouped tree fitting and fold feature caching."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from src.config import ID_COL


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


def _leave_one_out_scores(p: pd.Series) -> pd.DataFrame:
    """Summarize other rows' probabilities and logits within each customer."""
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
        "p_min": low.where(p.ne(low), second_min),
        "p_max": high.where(p.ne(high), second_max),
        "p_mean": (by_customer.transform("sum") - p) / other_count,
        "z_mean": other_z / other_count,
        "z_sum": other_z,
    }, index=p.index)


class _CustomerGroupedTreeFeatures:
    def __init__(
        self, rows: pd.DataFrame, *, n_inner_splits: int, seed: int, cache_dir: Path | None,
        cache_version: str, n_estimators_override: int | None, cache_options: tuple = (),
        customer_weighted: bool = False,
    ) -> None:
        self._rows = rows
        self._ids = rows.index.get_level_values(ID_COL)
        self.n_inner_splits = n_inner_splits
        self.seed = seed
        self.cache_dir = cache_dir
        self.n_estimators_override = n_estimators_override
        self.customer_weighted = customer_weighted
        if cache_dir is not None:
            digest = pd.util.hash_pandas_object(rows, index=True).to_numpy().tobytes()
            if customer_weighted:
                # Preserve the cache key for existing unweighted transformers.
                cache_options = (*cache_options, "customer_weighted")
            self._cache_config = (
                type(self).__name__, cache_version, tuple(rows.columns), hashlib.sha256(digest).hexdigest(),
                seed, n_inner_splits, n_estimators_override, cache_options,
            )

    def build_fold(
        self, train_ids: pd.Index | pd.Series, y_train: np.ndarray, *score_ids: pd.Index | pd.Series,
    ) -> tuple[pd.DataFrame, ...]:
        train = pd.Index(train_ids, name=ID_COL)
        score = tuple(pd.Index(ids, name=ID_COL) for ids in score_ids)
        y = np.asarray(y_train)
        if train.has_duplicates or y.shape != (len(train),) or not np.isin(y, [0, 1]).all():
            raise ValueError("Fold features require unique training customers and aligned binary labels.")
        if any(not train.intersection(ids).empty for ids in score):
            raise ValueError("Scoring customers must be disjoint from training customers.")
        y = y.astype(np.int8)
        cache_path = None
        if self.cache_dir is not None:
            key = json.dumps((self._cache_config, _MODEL_PARAMS, train.tolist(), y.tolist(), [ids.tolist() for ids in score]))
            cache_path = self.cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.parquet"
            if cache_path.exists():
                cached = pd.read_parquet(cache_path)
                endpoints = np.cumsum([0, len(train), *(len(ids) for ids in score)])
                return tuple(cached.iloc[a:b].copy() for a, b in zip(endpoints[:-1], endpoints[1:]))

        train_rows = self._rows.loc[self._ids.isin(train)]
        score_customers = score[0].append(score[1:]) if score else pd.Index([])
        score_rows = self._rows.loc[self._ids.isin(score_customers)]
        fitted, scored = self._build_features(train_rows, train, y, score_rows)
        result = (fitted.reindex(train), *(scored.reindex(ids) for ids in score))
        if cache_path is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.cache_dir, suffix=".parquet.tmp", delete=False) as file:
                pending = Path(file.name)
            try:
                pd.concat(result).to_parquet(pending)
                if not cache_path.exists():
                    pending.replace(cache_path)
            finally:
                pending.unlink(missing_ok=True)
        return result

    def _build_features(
        self, train_rows: pd.DataFrame, train: pd.Index, y: np.ndarray, score_rows: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        raise NotImplementedError

    def _folds(self, train: pd.Index, y: np.ndarray, seed: int, n_splits: int | None = None):
        folds = StratifiedKFold(n_splits=n_splits or self.n_inner_splits, shuffle=True, random_state=seed)
        return folds.split(train, y)

    def _crossfit(
        self, family: str, train_rows: pd.DataFrame, train: pd.Index, y: np.ndarray,
        score_rows: pd.DataFrame, seed: int, *, n_splits: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        ids = train_rows.index.get_level_values(ID_COL)
        inner_oof = np.empty(len(train_rows), dtype=np.float64)
        score_sum = np.zeros(len(score_rows), dtype=np.float64)
        for k, (tr, va) in enumerate(self._folds(train, y, seed, n_splits)):
            held = ids.isin(train[va])
            valid = train_rows.loc[held]
            prediction = self._predict_partition(
                family, train_rows.loc[~held], train[tr], y[tr],
                pd.concat([valid, score_rows]), seed + k,
            )
            inner_oof[held] = prediction[:len(valid)]
            score_sum += prediction[len(valid):]
        return inner_oof, score_sum / (n_splits or self.n_inner_splits)

    def _message_pass(
        self, train_rows: pd.DataFrame, train: pd.Index, y: np.ndarray, score_rows: pd.DataFrame,
        score_p1: np.ndarray, streams: list[tuple[str, str]],
        messages: Callable[[pd.DataFrame, np.ndarray], pd.DataFrame],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        seed = self.seed + 1000
        ids = train_rows.index.get_level_values(ID_COL)
        score = score_rows.join(messages(score_rows, score_p1))
        oof = np.empty((len(streams), len(train_rows)), dtype=np.float64)
        score_sum = np.zeros((len(streams), len(score)), dtype=np.float64)
        for k, (tr, va) in enumerate(self._folds(train, y, seed)):
            held = ids.isin(train[va])
            fit, valid = train_rows.loc[~held], train_rows.loc[held]
            # Share one nested Pass-1 fit across families within each Pass-2 split.
            fit_p1, valid_p1 = self._crossfit("lgb", fit, train[tr], y[tr], valid, self.seed, n_splits=4)
            fit = fit.join(messages(fit, fit_p1))
            scored = pd.concat([valid.join(messages(valid, valid_p1)), score])
            for stream, (family, _) in enumerate(streams):
                prediction = self._predict_partition(family, fit, train[tr], y[tr], scored, seed + k)
                oof[stream, held] = prediction[:len(valid)]
                score_sum[stream] += prediction[len(valid):]
        return list(zip(oof, score_sum / self.n_inner_splits))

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
        X_fit = pairs.loc[fit_rows]
        sample_weight = None
        if self.customer_weighted and len(X_fit):
            counts = X_fit.groupby(level=ID_COL, sort=False).transform("size")
            sample_weight = 1.0 / counts.to_numpy(dtype=np.float64)
            sample_weight /= sample_weight.mean()
        return self._predict_inner(
            family, X_fit, labels[positions[fit_rows]],
            pairs.loc[~fit_rows], labels[positions[~fit_rows]], predict, seed, float(labels.mean()),
            sample_weight=sample_weight,
        )

    def _predict_inner(
        self, family: str, X_train: pd.DataFrame, y_train: np.ndarray,
        X_stop: pd.DataFrame, y_stop: np.ndarray, X_score: pd.DataFrame, seed: int, prior: float,
        *, sample_weight: np.ndarray | None = None,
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
            from catboost import CatBoostClassifier, Pool

            model = CatBoostClassifier(
                depth=6, iterations=self.n_estimators_override or 2000, learning_rate=0.05,
                l2_leaf_reg=5.0, early_stopping_rounds=80, thread_count=6,
                allow_writing_files=False, verbose=False, random_seed=seed,
            )
            fit_options = {"eval_set": (X_stop, y_stop), "use_best_model": True} if stop else {}
            if sample_weight is not None:
                model.fit(Pool(X_train, y_train, weight=sample_weight), **fit_options)
                return model.predict_proba(X_score)[:, 1].astype(np.float64)
        if sample_weight is not None:
            fit_options["sample_weight"] = sample_weight
        model.fit(X_train, y_train, **fit_options)
        return model.predict_proba(X_score)[:, 1].astype(np.float64)
