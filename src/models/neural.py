"""Fold-local RankGauss preprocessing and a tabular neural classifier."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer

from src.models.base import BaseModel


class TabularMLPModel(BaseModel):
    name = "mlp"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.model = None
        self._numeric_columns: list[str] = []

    def _numeric_values(self, X: pd.DataFrame) -> np.ndarray:
        values = X[self._numeric_columns].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
        values[np.isinf(values)] = np.nan
        return values

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        cat_cols: list[str] | None = None,
    ) -> "TabularMLPModel":
        self._numeric_columns = X_train.drop(columns=cat_cols or []).select_dtypes("number").columns.tolist()
        if not self._numeric_columns:
            raise ValueError("mlp requires at least one numeric feature.")
        defaults: dict[str, Any] = {
            "hidden_layer_sizes": (256, 128, 64),
            "activation": "relu",
            "alpha": 1e-2,
            "batch_size": 512,
            "learning_rate_init": 1e-3,
            "max_iter": 60,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 8,
            "random_state": self.seed,
        }
        defaults.update(self.params)
        self.model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            QuantileTransformer(
                n_quantiles=min(1000, len(X_train)), output_distribution="normal",
                subsample=50000, random_state=self.seed,
            ),
            FunctionTransformer(np.clip, kw_args={"a_min": -5.0, "a_max": 5.0}),
            MLPClassifier(**defaults),
        )
        self.model.fit(self._numeric_values(X_train), y_train)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "Model must be fitted before predict_proba."
        scores = self.model.predict_proba(self._numeric_values(X))[:, 1].astype(np.float64)
        return np.clip(scores, np.finfo(np.float64).tiny, np.nextafter(1.0, 0.0))
