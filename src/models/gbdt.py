"""GBDT model wrappers: HistGBDT (sklearn), LightGBM, CatBoost, XGBoost."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

from src.metrics import ap_at_k
from src.models.base import BaseModel


def _fit_categorical_dtypes(
    df: pd.DataFrame, cat_cols: list[str] | None
) -> dict[str, pd.CategoricalDtype]:
    dtypes: dict[str, pd.CategoricalDtype] = {}
    if not cat_cols:
        return dtypes
    for c in cat_cols:
        if c in df.columns:
            cats = pd.Index(df[c].dropna().astype(str).unique())
            dtypes[c] = pd.CategoricalDtype(categories=cats)
    return dtypes


def _apply_categorical_dtypes(
    df: pd.DataFrame, cat_dtypes: dict[str, pd.CategoricalDtype]
) -> pd.DataFrame:
    if not cat_dtypes:
        return df
    out = df.copy()
    for c, dtype in cat_dtypes.items():
        if c in out.columns:
            s = out[c].astype("object")
            mask = s.notna()
            s_str = pd.Series(pd.NA, index=out.index, dtype="object")
            s_str.loc[mask] = s.loc[mask].astype(str)
            out[c] = pd.Categorical(s_str, dtype=dtype)
    return out


def _prepare_categoricals(
    df: pd.DataFrame, cat_cols: list[str] | None
) -> pd.DataFrame:
    return _apply_categorical_dtypes(df, _fit_categorical_dtypes(df, cat_cols))


class HistGBDTModel(BaseModel):
    """Zero-extra-dependency scikit-learn baseline."""

    name = "histgbdt"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.model: HistGradientBoostingClassifier | None = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        cat_cols: list[str] | None = None,
    ) -> "HistGBDTModel":
        defaults: dict[str, Any] = {
            "max_iter": 300,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 50,
            "l2_regularization": 1.0,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 20,
            "random_state": self.seed,
            "categorical_features": "from_dtype",
        }
        defaults.update(self.params)
        X_tr = _prepare_categoricals(X_train, cat_cols)
        self.model = HistGradientBoostingClassifier(**defaults)
        self.model.fit(X_tr, y_train)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "Model must be fitted before predict_proba."
        return self.model.predict_proba(X)[:, 1].astype(np.float64)


class LightGBMModel(BaseModel):
    """LightGBM classifier with optional AP@20% evaluation tracking."""

    name = "lightgbm"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.model: Any = None
        self._cat_cols: list[str] = []
        self._cat_dtypes: dict[str, pd.CategoricalDtype] = {}

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        cat_cols: list[str] | None = None,
    ) -> "LightGBMModel":
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "LightGBM is not installed. Run `pip install lightgbm`."
            ) from exc

        self._cat_cols = list(cat_cols or [])
        defaults: dict[str, Any] = {
            "objective": "binary",
            "metric": "binary_logloss",
            "n_estimators": 2000,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 60,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "random_state": self.seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        early_stopping_rounds = int(self.params.get("early_stopping_rounds", 100))
        fit_params = {k: v for k, v in self.params.items() if k != "early_stopping_rounds"}
        defaults.update(fit_params)

        self._cat_dtypes = _fit_categorical_dtypes(X_train, self._cat_cols)
        X_tr = _apply_categorical_dtypes(X_train, self._cat_dtypes)
        self.model = lgb.LGBMClassifier(**defaults)

        if X_val is not None and y_val is not None:
            X_va = _apply_categorical_dtypes(X_val, self._cat_dtypes)
            # Early stop on smooth binary_logloss (first_metric_only=True) to avoid
            # single-fold AP@20% early-stopping noise (+/-0.003 fold variance).
            fit_kwargs: dict[str, Any] = {
                "callbacks": [
                    lgb.early_stopping(
                        early_stopping_rounds,
                        first_metric_only=True,
                        verbose=False,
                    )
                ]
            }
            try:
                self.model.fit(X_tr, y_train, eval_X=X_va, eval_y=y_val, **fit_kwargs)
            except TypeError:
                self.model.fit(X_tr, y_train, eval_set=[(X_va, y_val)], **fit_kwargs)
        else:
            self.model.fit(X_tr, y_train)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "Model must be fitted before predict_proba."
        X_ev = _apply_categorical_dtypes(X, self._cat_dtypes)
        return self.model.predict_proba(X_ev)[:, 1].astype(np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series | None:
        if self.model is None:
            return None
        return pd.Series(
            self.model.booster_.feature_importance(importance_type="gain"),
            index=feature_names,
            name="gain",
        ).sort_values(ascending=False)


def _cohort_query_order(
    scoring_dates: pd.Series, seed: int, query_size: int = 500
) -> tuple[np.ndarray, list[int]]:
    """Shuffle row positions into contiguous, cohort-pure ranking queries."""
    if query_size < 1:
        raise ValueError("Ranking query_size must be positive.")
    dates = pd.Series(pd.to_datetime(scoring_dates)).reset_index(drop=True)
    if dates.empty or dates.isna().any():
        raise ValueError("Ranking queries require a scoring date for every row.")
    rng = np.random.default_rng(seed)
    shuffled = []
    sizes = []
    for positions in dates.groupby(dates).indices.values():
        shuffled.append(rng.permutation(positions))
        full, tail = divmod(len(positions), query_size)
        cohort_sizes = [query_size] * full
        if tail:
            if cohort_sizes and 2 * tail < query_size:
                cohort_sizes[-1] += tail
            else:
                cohort_sizes.append(tail)
        sizes.extend(cohort_sizes)
    return np.concatenate(shuffled), sizes


def _ranking_query_rows(
    features: pd.DataFrame | None,
    labels: np.ndarray | None,
    scoring_dates: pd.Series | None,
    seed: int,
    query_size: int = 500,
) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    if (features is None or labels is None or scoring_dates is None
            or len(features) != len(labels) or len(features) != len(scoring_dates)):
        raise ValueError("Ranking requires aligned features, labels, and scoring dates.")
    order, groups = _cohort_query_order(scoring_dates, seed, query_size)
    return features.iloc[order], np.asarray(labels)[order], groups


def _ranking_probabilities(margins: np.ndarray) -> np.ndarray:
    scores = expit(np.asarray(margins, dtype=np.float64))
    return np.clip(scores, np.finfo(np.float64).tiny, np.nextafter(1.0, 0.0))


class LightGBMRankModel(LightGBMModel):
    """LightGBM ranking with queries formed independently within each scoring date."""

    name = "lgb_rank"

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        cat_cols: list[str] | None = None,
        *,
        scoring_dates: pd.Series | None = None,
        val_scoring_dates: pd.Series | None = None,
    ) -> "LightGBMRankModel":
        import lightgbm as lgb

        fit_params = self.params.copy()
        query_size = int(fit_params.pop("query_size", 500))
        eval_at = fit_params.pop("eval_at", [100])
        stopping_rounds = int(fit_params.pop("early_stopping_rounds", 100))
        X_tr, y_tr, groups = _ranking_query_rows(X_train, y_train, scoring_dates, self.seed, query_size)
        self._cat_cols = list(cat_cols or [])
        self._cat_dtypes = _fit_categorical_dtypes(X_train, self._cat_cols)
        X_tr = _apply_categorical_dtypes(X_tr, self._cat_dtypes)

        defaults: dict[str, Any] = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "lambdarank_truncation_level": 100,
            "learning_rate": 0.02,
            "num_leaves": 31,
            "min_child_samples": 80,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.5,
            "reg_alpha": 2.0,
            "reg_lambda": 10.0,
            "n_estimators": 2500,
            "random_state": self.seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        defaults.update(fit_params)
        self.model = lgb.LGBMRanker(**defaults)

        if X_val is None and y_val is None:
            self.model.fit(X_tr, y_tr, group=groups, eval_at=eval_at)
            return self
        X_va, y_va, val_groups = _ranking_query_rows(X_val, y_val, val_scoring_dates, self.seed, query_size)
        X_va = _apply_categorical_dtypes(X_va, self._cat_dtypes)
        kwargs = {
            "group": groups,
            "eval_group": [val_groups],
            "eval_at": eval_at,
            "callbacks": [lgb.early_stopping(stopping_rounds, first_metric_only=True, verbose=False)],
        }
        try:
            self.model.fit(X_tr, y_tr, eval_X=X_va, eval_y=y_va, **kwargs)
        except TypeError:
            self.model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], **kwargs)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "Model must be fitted before predict_proba."
        X_ev = _apply_categorical_dtypes(X, self._cat_dtypes)
        return _ranking_probabilities(self.model.predict(X_ev, raw_score=True))


class CatBoostModel(BaseModel):
    """CatBoost classifier with native categorical handling."""

    name = "catboost"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.model: Any = None
        self._cat_cols: list[str] = []
        self._cat_dtypes: dict[str, pd.CategoricalDtype] = {}

    def _prepare_features(self, features: pd.DataFrame) -> pd.DataFrame:
        prepared = features.copy()
        for column in self._cat_cols:
            prepared[column] = prepared[column].astype("object").fillna("__MISSING__").astype(str)
        return prepared

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        cat_cols: list[str] | None = None,
    ) -> "CatBoostModel":
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError(
                "CatBoost is not installed. Run `pip install catboost`."
            ) from exc

        self._cat_cols = list(cat_cols or [])
        defaults: dict[str, Any] = {
            "loss_function": "Logloss",
            "eval_metric": "PRAUC",
            "iterations": 2500,
            "learning_rate": 0.04,
            "depth": 6,
            "l2_leaf_reg": 5.0,
            "random_seed": self.seed,
            "early_stopping_rounds": 120,
            "verbose": False,
            "thread_count": -1,
        }
        defaults.update(self.params)

        X_tr = self._prepare_features(X_train)

        self.model = CatBoostClassifier(**defaults)
        if X_val is not None and y_val is not None:
            X_va = self._prepare_features(X_val)
            self.model.fit(
                X_tr,
                y_train,
                cat_features=self._cat_cols or None,
                eval_set=(X_va, y_val),
                use_best_model=True,
            )
        else:
            self.model.fit(X_tr, y_train, cat_features=self._cat_cols or None)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "Model must be fitted before predict_proba."
        X_ev = self._prepare_features(X)
        return self.model.predict_proba(X_ev)[:, 1].astype(np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series | None:
        if self.model is None:
            return None
        return pd.Series(
            self.model.get_feature_importance(),
            index=feature_names,
            name="importance",
        ).sort_values(ascending=False)


class CatBoostRankModel(CatBoostModel):
    """QuerySoftMax ranking on cohort-pure queries."""

    name = "cat_rank"

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        cat_cols: list[str] | None = None,
        *,
        scoring_dates: pd.Series | None = None,
        val_scoring_dates: pd.Series | None = None,
    ) -> "CatBoostRankModel":
        from catboost import CatBoostRanker, Pool

        self._cat_cols = list(cat_cols or [])
        defaults: dict[str, Any] = {
            "loss_function": "QuerySoftMax",
            "eval_metric": "NDCG:top=100",
            "iterations": 2500,
            "learning_rate": 0.04,
            "depth": 6,
            "l2_leaf_reg": 8.0,
            "random_seed": self.seed,
            "early_stopping_rounds": 120,
            "verbose": False,
            "thread_count": -1,
            "allow_writing_files": False,
        }
        defaults.update(self.params)

        def pool(X, y, dates):
            features, labels, groups = _ranking_query_rows(X, y, dates, self.seed)
            return Pool(
                self._prepare_features(features), labels,
                group_id=np.repeat(np.arange(len(groups)), groups),
                cat_features=self._cat_cols or None,
            )

        train_pool = pool(X_train, y_train, scoring_dates)
        val_pool = pool(X_val, y_val, val_scoring_dates) if X_val is not None or y_val is not None else None
        self.model = CatBoostRanker(**defaults)
        self.model.fit(train_pool, eval_set=val_pool, use_best_model=val_pool is not None)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "Model must be fitted before predict_proba."
        return _ranking_probabilities(self.model.predict(self._prepare_features(X)))

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series | None:
        if self.model is None:
            return None
        return pd.Series(
            self.model.get_feature_importance(type="PredictionValuesChange"),
            index=feature_names,
            name="importance",
        ).sort_values(ascending=False)


class XGBoostModel(BaseModel):
    """XGBoost classifier using fast histogram tree method."""

    name = "xgboost"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.model: Any = None
        self._cat_cols: list[str] = []
        self._cat_dtypes: dict[str, pd.CategoricalDtype] = {}

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        cat_cols: list[str] | None = None,
    ) -> "XGBoostModel":
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError(
                "XGBoost is not installed. Run `pip install xgboost`."
            ) from exc

        self._cat_cols = list(cat_cols or [])
        defaults: dict[str, Any] = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "enable_categorical": True,
            "n_estimators": 2000,
            "learning_rate": 0.03,
            "max_depth": 6,
            "min_child_weight": 30,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "early_stopping_rounds": 100,
            "random_state": self.seed,
            "n_jobs": -1,
        }
        defaults.update(self.params)

        self._cat_dtypes = _fit_categorical_dtypes(X_train, self._cat_cols)
        X_tr = _apply_categorical_dtypes(X_train, self._cat_dtypes)
        self.model = xgb.XGBClassifier(**defaults)
        if X_val is not None and y_val is not None:
            X_va = _apply_categorical_dtypes(X_val, self._cat_dtypes)
            self.model.fit(X_tr, y_train, eval_set=[(X_va, y_val)], verbose=False)
        else:
            # Remove early_stopping_rounds if no eval_set
            self.model.set_params(early_stopping_rounds=None)
            self.model.fit(X_tr, y_train, verbose=False)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "Model must be fitted before predict_proba."
        X_ev = _apply_categorical_dtypes(X, self._cat_dtypes)
        return self.model.predict_proba(X_ev)[:, 1].astype(np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series | None:
        if self.model is None:
            return None
        return pd.Series(
            self.model.feature_importances_,
            index=feature_names,
            name="gain",
        ).sort_values(ascending=False)


class XGBRankModel(XGBoostModel):
    """XGBoost NDCG ranking on cohort-pure queries."""

    name = "xgb_rank"

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        cat_cols: list[str] | None = None,
        *,
        scoring_dates: pd.Series | None = None,
        val_scoring_dates: pd.Series | None = None,
    ) -> "XGBRankModel":
        import xgboost as xgb

        self._cat_cols = list(cat_cols or [])
        self._cat_dtypes = _fit_categorical_dtypes(X_train, self._cat_cols)
        X_tr, y_tr, groups = _ranking_query_rows(X_train, y_train, scoring_dates, self.seed)
        X_tr = _apply_categorical_dtypes(X_tr, self._cat_dtypes)
        defaults: dict[str, Any] = {
            "objective": "rank:ndcg",
            "eval_metric": "ndcg@100",
            "tree_method": "hist",
            "enable_categorical": True,
            "learning_rate": 0.02,
            "max_depth": 5,
            "min_child_weight": 40,
            "subsample": 0.8,
            "colsample_bytree": 0.5,
            "reg_alpha": 2.0,
            "reg_lambda": 10.0,
            "n_estimators": 2500,
            "early_stopping_rounds": 100,
            "random_state": self.seed,
            "n_jobs": -1,
        }
        defaults.update(self.params)
        self.model = xgb.XGBRanker(**defaults)
        if X_val is None and y_val is None:
            self.model.set_params(early_stopping_rounds=None)
            self.model.fit(X_tr, y_tr, group=groups, verbose=False)
            return self
        X_va, y_va, val_groups = _ranking_query_rows(X_val, y_val, val_scoring_dates, self.seed)
        X_va = _apply_categorical_dtypes(X_va, self._cat_dtypes)
        self.model.fit(X_tr, y_tr, group=groups, eval_set=[(X_va, y_va)], eval_group=[val_groups], verbose=False)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "Model must be fitted before predict_proba."
        X_ev = _apply_categorical_dtypes(X, self._cat_dtypes)
        return _ranking_probabilities(self.model.predict(X_ev, output_margin=True))
