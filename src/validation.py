"""Validation splitters tailored to multi-cohort temporal scoring."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import DATE_COL, N_FOLDS, RANDOM_SEED, TARGET_COL, TEMPORAL_VAL_DATE


def make_stratified_cohort_folds(
    df: pd.DataFrame,
    n_splits: int = N_FOLDS,
    seed: int = RANDOM_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create K-fold splits stratified jointly by (scoring_date, target).

    All 75,000 customers in train.csv are unique (0 overlap across cohorts or
    with test.csv), so joint (scoring_date, target) stratification ensures every
    fold preserves the exact temporal and class balance.
    """
    strata = df[DATE_COL].astype(str) + "_" + df[TARGET_COL].astype(str)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(df, strata))


def make_temporal_holdout_split(
    df: pd.DataFrame,
    val_date: str = TEMPORAL_VAL_DATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Train on all cohorts strictly before `val_date`, validate on `val_date`.

    Default: train on 2022-01-01 + 2022-02-01 (50k), validate on 2022-03-01 (25k).
    Directly tests forward-in-time generalization to the 2022-04-01 test cohort.
    """
    dates = pd.to_datetime(df[DATE_COL])
    cutoff = pd.Timestamp(val_date)
    train_idx = np.flatnonzero((dates < cutoff).to_numpy())
    val_idx = np.flatnonzero((dates == cutoff).to_numpy())
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError(
            f"Invalid temporal split for val_date={val_date}: "
            f"train={len(train_idx)}, val={len(val_idx)}"
        )
    return train_idx, val_idx


def iter_rolling_temporal_splits(
    df: pd.DataFrame,
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield expanding-window temporal splits: (Jan -> Feb), (Jan+Feb -> Mar)."""
    dates = pd.to_datetime(df[DATE_COL])
    unique_dates = sorted(dates.unique())
    for val_dt in unique_dates[1:]:
        train_idx = np.flatnonzero((dates < val_dt).to_numpy())
        val_idx = np.flatnonzero((dates == val_dt).to_numpy())
        yield pd.Timestamp(val_dt).strftime("%Y-%m-%d"), train_idx, val_idx
