"""Factory registry for models."""

from __future__ import annotations

from typing import Any

from src.models.base import BaseModel
from src.models.gbdt import (
    CatBoostModel,
    CatBoostRankModel,
    CatBoostTwoStageTopReranker,
    HistGBDTModel,
    LightGBMModel,
    LightGBMRankModel,
    TwoStageTopReranker,
    XGBRankModel,
    XGBoostModel,
)
from src.models.neural import TabularMLPModel


MODEL_REGISTRY: dict[str, type[BaseModel]] = {
    "histgbdt": HistGBDTModel,
    "lightgbm": LightGBMModel,
    "lgb_rank": LightGBMRankModel,
    "lgb_top45": TwoStageTopReranker,
    "mlp": TabularMLPModel,
    "catboost": CatBoostModel,
    "cat_top40": CatBoostTwoStageTopReranker,
    "cat_rank": CatBoostRankModel,
    "xgboost": XGBoostModel,
    "xgb_rank": XGBRankModel,
}


def list_models() -> list[str]:
    return list(MODEL_REGISTRY.keys())


def create_model(
    model_name: str,
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> BaseModel:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {list_models()}"
        )
    return MODEL_REGISTRY[model_name](params=params, seed=seed)
