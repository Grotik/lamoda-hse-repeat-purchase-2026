"""Competition evaluation metric (AP@20%) and auxiliary diagnostics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from src.config import AP_TOP_FRACTION


def ap_at_k(
    y_true: np.ndarray | pd.Series | list[int],
    y_score: np.ndarray | pd.Series | list[float],
    top_fraction: float = AP_TOP_FRACTION,
) -> float:
    """Compute exact competition AP@20% metric.

    Formula:
        K = ceil(top_fraction * N)
        AP@K = (1 / min(K, N_positive)) * sum_{i=1..K} Precision@i * y_i
    after sorting by y_score descending.

    Uses stable mergesort for deterministic ordering; check `top_k_tie_ratio`
    to ensure predictions do not suffer from excessive ties.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_score_arr = np.asarray(y_score, dtype=np.float64)

    if y_true_arr.shape != y_score_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true={y_true_arr.shape} vs y_score={y_score_arr.shape}"
        )
    if y_true_arr.ndim != 1:
        raise ValueError(f"Expected 1D arrays, got ndim={y_true_arr.ndim}")
    if np.isnan(y_score_arr).any() or np.isinf(y_score_arr).any():
        raise ValueError("y_score contains NaN or Inf values.")

    n = len(y_true_arr)
    if n == 0:
        return 0.0

    n_positive = int(y_true_arr.sum())
    if n_positive == 0:
        return 0.0

    k = max(1, math.ceil(top_fraction * n))
    denom = min(k, n_positive)

    order = np.argsort(-y_score_arr, kind="mergesort")
    y_top = y_true_arr[order[:k]]

    cum_pos = np.cumsum(y_top, dtype=np.float64)
    ranks = np.arange(1, len(y_top) + 1, dtype=np.float64)
    precision_at_i = cum_pos / ranks

    return float(np.sum(precision_at_i * y_top) / denom)


def precision_at_k(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
    top_fraction: float = AP_TOP_FRACTION,
) -> float:
    """Fraction of positives among top ceil(top_fraction * N) predictions."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_score_arr = np.asarray(y_score, dtype=np.float64)
    n = len(y_true_arr)
    if n == 0:
        return 0.0
    k = max(1, math.ceil(top_fraction * n))
    order = np.argsort(-y_score_arr, kind="mergesort")
    return float(y_true_arr[order[:k]].mean())


def top_k_tie_ratio(
    y_score: np.ndarray | pd.Series,
    top_fraction: float = AP_TOP_FRACTION,
) -> float:
    """Fraction of duplicate scores inside the top K slice (0.0 = all unique)."""
    y_score_arr = np.asarray(y_score, dtype=np.float64)
    n = len(y_score_arr)
    if n == 0:
        return 0.0
    k = max(1, math.ceil(top_fraction * n))
    top_scores = np.sort(y_score_arr)[::-1][:k]
    n_unique = len(np.unique(top_scores))
    return float(1.0 - n_unique / k)


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
    scoring_dates: np.ndarray | pd.Series | None = None,
    top_fraction: float = AP_TOP_FRACTION,
) -> dict[str, Any]:
    """Compute primary competition metrics and per-cohort diagnostics.

    Because test.csv consists of a single scoring_date (25,000 customers),
    `mean_monthly_ap20` (average AP@20% computed separately per scoring_date)
    mirrors the leaderboard evaluation geometry much more faithfully than
    pooled AP@20% alone.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_score_arr = np.asarray(y_score, dtype=np.float64)

    metrics: dict[str, Any] = {
        "ap20_pooled": ap_at_k(y_true_arr, y_score_arr, top_fraction=top_fraction),
        "p20_pooled": precision_at_k(y_true_arr, y_score_arr, top_fraction=top_fraction),
        "roc_auc": float(roc_auc_score(y_true_arr, y_score_arr))
        if len(np.unique(y_true_arr)) > 1
        else 0.0,
        "pr_auc": float(average_precision_score(y_true_arr, y_score_arr))
        if len(np.unique(y_true_arr)) > 1
        else 0.0,
        "top20_tie_ratio": top_k_tie_ratio(y_score_arr, top_fraction=top_fraction),
    }

    # Logloss only if scores are valid probabilities
    if np.all((y_score_arr >= 0.0) & (y_score_arr <= 1.0)) and len(np.unique(y_true_arr)) > 1:
        clipped = np.clip(y_score_arr, 1e-7, 1.0 - 1e-7)
        metrics["logloss"] = float(log_loss(y_true_arr, clipped))

    if scoring_dates is not None:
        dates_ser = pd.Series(scoring_dates).astype(str).reset_index(drop=True)
        per_date: dict[str, float] = {}
        for dt in sorted(dates_ser.unique()):
            mask = (dates_ser == dt).to_numpy()
            per_date[dt] = ap_at_k(
                y_true_arr[mask], y_score_arr[mask], top_fraction=top_fraction
            )
        metrics["per_date_ap20"] = per_date
        metrics["mean_monthly_ap20"] = float(np.mean(list(per_date.values())))
    else:
        metrics["mean_monthly_ap20"] = metrics["ap20_pooled"]

    return metrics
