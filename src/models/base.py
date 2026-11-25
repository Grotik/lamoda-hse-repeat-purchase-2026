"""Base model interface for tabular repeat-purchase models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


class BaseModel(ABC):
    """Unified interface for all models in the pipeline."""

    name: str

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        self.params = dict(params or {})
        self.seed = seed

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        cat_cols: list[str] | None = None,
    ) -> "BaseModel":
        ...

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return 1D float64 scores (higher = more likely repeat purchase)."""
        ...

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series | None:
        return None
