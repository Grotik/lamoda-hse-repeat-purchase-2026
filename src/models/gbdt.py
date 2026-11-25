"""GBDT model wrappers: HistGBDT (sklearn), LightGBM, CatBoost, XGBoost."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.metrics import ap_at_k
from src.models.base import BaseModel


def _prepare_categoricals(
    df: pd.DataFrame, cat_cols: list[str] | None
) -> pd.DataFrame:
    if not cat_cols:
        return df
    out = df.copy()
    for c in cat_cols:
        if c in out.columns:
            out[c] = out[c].astype("category")
    return out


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

        X_tr = _prepare_categoricals(X_train, self._cat_cols)
        self.model = lgb.LGBMClassifier(**defaults)

        if X_val is not None and y_val is not None:
            X_va = _prepare_categoricals(X_val, self._cat_cols)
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
        X_ev = _prepare_categoricals(X, self._cat_cols)
        return self.model.predict_proba(X_ev)[:, 1].astype(np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series | None:
        if self.model is None:
            return None
        return pd.Series(
            self.model.booster_.feature_importance(importance_type="gain"),
            index=feature_names,
            name="gain",
        ).sort_values(ascending=False)


class CatBoostModel(BaseModel):
    """CatBoost classifier with native categorical handling."""

    name = "catboost"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.model: Any = None
        self._cat_cols: list[str] = []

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

        X_tr = X_train.copy()
        for c in self._cat_cols:
            X_tr[c] = X_tr[c].astype(str).fillna("__MISSING__")

        self.model = CatBoostClassifier(**defaults)
        if X_val is not None and y_val is not None:
            X_va = X_val.copy()
            for c in self._cat_cols:
                X_va[c] = X_va[c].astype(str).fillna("__MISSING__")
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
        X_ev = X.copy()
        for c in self._cat_cols:
            X_ev[c] = X_ev[c].astype(str).fillna("__MISSING__")
        return self.model.predict_proba(X_ev)[:, 1].astype(np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series | None:
        if self.model is None:
            return None
        return pd.Series(
            self.model.get_feature_importance(),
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
            "eval_metric": "aucpr",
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

        X_tr = _prepare_categoricals(X_train, self._cat_cols)
        self.model = xgb.XGBClassifier(**defaults)
        if X_val is not None and y_val is not None:
            X_va = _prepare_categoricals(X_val, self._cat_cols)
            self.model.fit(X_tr, y_train, eval_set=[(X_va, y_val)], verbose=False)
        else:
            # Remove early_stopping_rounds if no eval_set
            self.model.set_params(early_stopping_rounds=None)
            self.model.fit(X_tr, y_train, verbose=False)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "Model must be fitted before predict_proba."
        X_ev = _prepare_categoricals(X, self._cat_cols)
        return self.model.predict_proba(X_ev)[:, 1].astype(np.float64)

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series | None:
        if self.model is None:
            return None
        return pd.Series(
            self.model.feature_importances_,
            index=feature_names,
            name="gain",
        ).sort_values(ascending=False)
