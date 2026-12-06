"""GBDT model wrappers: HistGBDT (sklearn), LightGBM, CatBoost, XGBoost."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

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
            out[c] = pd.Categorical(s_str.where(s_str.isin(dtype.categories)), dtype=dtype)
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
        sample_weight: np.ndarray | None = None,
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
                "sample_weight": sample_weight,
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
            self.model.fit(X_tr, y_train, sample_weight=sample_weight)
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


class TwoStageTopReranker(BaseModel):
    """Cross-fit a broad classifier and fit a second model on its top candidates."""

    name = "lgb_top45"
    _default_candidate_quantile = 0.55

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self._candidate_quantile = float(self.params.get("candidate_quantile", self._default_candidate_quantile))
        self._stage2_weight = float(self.params.get("stage2_weight", 0.5))
        if not 0.0 <= self._candidate_quantile <= 1.0:
            raise ValueError("candidate_quantile must be between 0 and 1.")
        if not 0.0 <= self._stage2_weight <= 1.0:
            raise ValueError("stage2_weight must be between 0 and 1.")
        self._stage1: list[LightGBMModel] = []
        self._stage2: BaseModel | None = None

    def _predict_stage1(self, X: pd.DataFrame) -> np.ndarray:
        return np.mean([model.predict_proba(X) for model in self._stage1], axis=0)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        cat_cols: list[str] | None = None,
    ) -> "TwoStageTopReranker":
        if (X_val is None) != (y_val is None):
            raise ValueError("Reranker validation requires both features and labels.")
        self._stage1 = []
        self._stage2 = None
        y_train = np.asarray(y_train)
        p1_train = np.empty(len(X_train), dtype=np.float64)
        folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed)
        stage1_params = {"n_estimators": 600, **self.params.get("stage1_params", {})}
        for fold, (inner_train, inner_holdout) in enumerate(folds.split(X_train, y_train)):
            model = LightGBMModel(stage1_params, seed=self.seed + fold)
            # The held-out rows and labels do not participate in this model's fit or iteration selection.
            model.fit(X_train.iloc[inner_train], y_train[inner_train], cat_cols=cat_cols)
            p1_train[inner_holdout] = model.predict_proba(X_train.iloc[inner_holdout])
            self._stage1.append(model)

        threshold = np.quantile(p1_train, self._candidate_quantile)
        train_candidates = p1_train >= threshold
        candidate_labels = y_train[train_candidates]
        if np.unique(candidate_labels).size < 2:
            return self

        candidate_validation = {}
        if X_val is not None and y_val is not None and len(X_val):
            valid_candidates = self._predict_stage1(X_val) >= threshold
            if valid_candidates.any():
                candidate_validation = {
                    "X_val": X_val.iloc[valid_candidates], "y_val": np.asarray(y_val)[valid_candidates]
                }
        self._stage2 = self._make_stage2()
        self._stage2.fit(
            X_train.iloc[train_candidates], candidate_labels, cat_cols=cat_cols, **candidate_validation
        )
        return self

    def _make_stage2(self) -> BaseModel:
        params = {
            "learning_rate": 0.02,
            "num_leaves": 31,
            "min_child_samples": 80,
            "colsample_bytree": 0.5,
            "subsample": 0.8,
            "reg_alpha": 2.0,
            "reg_lambda": 10.0,
            "n_estimators": 2000,
            **self.params.get("stage2_params", {}),
        }
        return LightGBMModel(params, seed=self.seed)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self._stage1, "Model must be fitted before predict_proba."
        p1 = self._predict_stage1(X)
        if self._stage2 is None:
            return np.clip(p1, 1e-15, 1.0 - 1e-15)
        p2 = self._stage2.predict_proba(X)
        p1_logit = logit(np.clip(p1, 1e-15, 1.0 - 1e-15))
        p2_logit = logit(np.clip(p2, 1e-15, 1.0 - 1e-15))
        return expit((1.0 - self._stage2_weight) * p1_logit + self._stage2_weight * p2_logit)

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series | None:
        if self._stage2 is not None:
            return self._stage2.get_feature_importance(feature_names)
        return None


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
        sample_weight: np.ndarray | None = None,
    ) -> "CatBoostModel":
        try:
            from catboost import CatBoostClassifier, Pool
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
        train_pool = Pool(X_tr, y_train, cat_features=self._cat_cols or None, weight=sample_weight)

        self.model = CatBoostClassifier(**defaults)
        if X_val is not None and y_val is not None:
            X_va = self._prepare_features(X_val)
            self.model.fit(
                train_pool,
                eval_set=Pool(X_va, y_val, cat_features=self._cat_cols or None),
                use_best_model=True,
            )
        else:
            self.model.fit(train_pool)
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


class CatBoostTwoStageTopReranker(TwoStageTopReranker):
    """Cross-fitted LightGBM candidate selection with native CatBoost reranking."""

    name = "cat_top40"
    _default_candidate_quantile = 0.60

    def _make_stage2(self) -> BaseModel:
        params = {
            "depth": 6, "iterations": 2500, "learning_rate": 0.03, "l2_leaf_reg": 8.0,
            "early_stopping_rounds": 100, "thread_count": 6, "allow_writing_files": False,
            **self.params.get("stage2_params", {}),
        }
        return CatBoostModel(params, seed=self.seed)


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
        sample_weight: np.ndarray | None = None,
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
            self.model.fit(X_tr, y_train, sample_weight=sample_weight, eval_set=[(X_va, y_val)], verbose=False)
        else:
            # Remove early_stopping_rounds if no eval_set
            self.model.set_params(early_stopping_rounds=None)
            self.model.fit(X_tr, y_train, sample_weight=sample_weight, verbose=False)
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
