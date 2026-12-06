"""Feature block registry and leakage-safe feature matrix assembly."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import CACHE_DIR, DATE_COL, ID_COL, LAG_DAYS, TARGET_COL
from src.data import prepare_customer_orders
from src.features.base import FeatureBlock, FeatureContext, build_order_baskets
from src.features.cat_cycles import CategoryCyclesFeatureBlock
from src.features.cat_seq import CategorySequenceFeatureBlock
from src.features.catalog import CatalogAffinityFeatureBlock
from src.features.catalog_deep import (
    CatalogCatsFeatureBlock,
    CatalogDeepFeatureBlock,
    CatalogDeepNumericFeatureBlock,
)
from src.features.cohort_norm import CohortNormFeatureBlock
from src.features.pricing_category import PricingCategoryFeatureBlock
from src.features.rfm import RFMFeatureBlock
from src.features.sessions_rhythm import SessionsCoreFeatureBlock, SessionsRhythmFeatureBlock
from src.features.tempo_cycles import TempoCyclesFeatureBlock
from src.features.temporal import TemporalRhythmFeatureBlock
from src.features.vip_churn import VipChurnFeatureBlock


FEATURE_REGISTRY: dict[str, FeatureBlock] = {
    "rfm": RFMFeatureBlock(),
    "temporal": TemporalRhythmFeatureBlock(),
    "catalog": CatalogAffinityFeatureBlock(),
    "sessions_rhythm": SessionsRhythmFeatureBlock(),
    "sessions_core": SessionsCoreFeatureBlock(),
    "pricing_category": PricingCategoryFeatureBlock(),
    "cohort_norm": CohortNormFeatureBlock(),
    "catalog_deep": CatalogDeepFeatureBlock(),
    "catalog_deep_num": CatalogDeepNumericFeatureBlock(),
    "catalog_cats": CatalogCatsFeatureBlock(),
    "tempo_cycles": TempoCyclesFeatureBlock(),
    "cat_cycles": CategoryCyclesFeatureBlock(),
    "cat_seq": CategorySequenceFeatureBlock(),
    "vip_churn": VipChurnFeatureBlock(),
}

FORBIDDEN_FEATURE_COLS = {ID_COL, DATE_COL, TARGET_COL, "cutoff_date", "order_date"}


def list_feature_blocks() -> list[str]:
    return list(FEATURE_REGISTRY.keys())


def build_feature_matrix(
    targets_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    products_df: pd.DataFrame,
    block_names: Iterable[str] = ("rfm", "temporal", "catalog"),
    lag_days: int = LAG_DAYS,
    cache_tag: str | None = None,
    use_cache: bool = False,
    cache_dir: Path = CACHE_DIR,
) -> tuple[pd.DataFrame, dict]:
    """Assemble feature matrix aligned row-for-row with `targets_df`.

    Enforces temporal cutoff (`order_date <= scoring_date - lag_days`) before
    any feature block sees the orders table.
    """
    names = list(block_names)
    unknown = [n for n in names if n not in FEATURE_REGISTRY]
    if unknown:
        raise ValueError(
            f"Unknown feature blocks: {unknown}. Available: {list_feature_blocks()}"
        )

    cache_path: Path | None = None
    if use_cache and cache_tag:
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.md5(
            json.dumps({"tag": cache_tag, "blocks": names, "lag": lag_days}).encode()
        ).hexdigest()[:12]
        cache_path = cache_dir / f"features_{cache_tag}_{key}.parquet"
        if cache_path.exists():
            return pd.read_parquet(cache_path), {"cache_hit": True, "cache_path": str(cache_path)}

    filtered_orders, audit = prepare_customer_orders(
        targets_df=targets_df,
        orders_df=orders_df,
        products_df=products_df,
        lag_days=lag_days,
    )
    baskets = build_order_baskets(filtered_orders)
    ctx = FeatureContext(
        targets=targets_df[[ID_COL, DATE_COL]].copy(),
        orders=filtered_orders,
        baskets=baskets,
        products=products_df,
    )

    base_index = pd.Index(targets_df[ID_COL].values, name=ID_COL)
    parts: list[pd.DataFrame] = []
    for name in names:
        block_df = FEATURE_REGISTRY[name].build(ctx)
        block_df = block_df.reindex(base_index)
        parts.append(block_df)

    X = pd.concat(parts, axis=1)
    leaked = set(X.columns) & FORBIDDEN_FEATURE_COLS
    if leaked:
        raise RuntimeError(f"Forbidden columns detected in feature matrix: {sorted(leaked)}")

    if X.columns.duplicated().any():
        dups = X.columns[X.columns.duplicated()].tolist()
        raise RuntimeError(f"Duplicate feature column names across blocks: {dups}")

    X = X.reset_index(drop=True)

    if cache_path is not None:
        X.to_parquet(cache_path, index=False)

    return X, {"cache_hit": False, "audit": audit, "blocks": names}
