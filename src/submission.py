"""Submission generation and strict Kaggle format validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import ID_COL, SUBMISSION_SCORE_COL
from src.metrics import top_k_tie_ratio


def validate_submission(
    sub_df: pd.DataFrame,
    sample_sub_df: pd.DataFrame,
    strict_prob_range: bool = True,
) -> dict[str, Any]:
    """Verify Kaggle submission matches competition format & sanity invariants."""
    expected_cols = [ID_COL, SUBMISSION_SCORE_COL]
    if list(sub_df.columns) != expected_cols:
        raise ValueError(
            f"Invalid columns: got {list(sub_df.columns)}, expected {expected_cols}"
        )

    if len(sub_df) != len(sample_sub_df):
        raise ValueError(
            f"Row count mismatch: got {len(sub_df)}, expected {len(sample_sub_df)}"
        )

    if not np.array_equal(sub_df[ID_COL].values, sample_sub_df[ID_COL].values):
        raise ValueError("customer_id values or ordering do not match sample_submission.csv!")

    scores = sub_df[SUBMISSION_SCORE_COL].to_numpy(dtype=np.float64)
    if np.isnan(scores).any() or np.isinf(scores).any():
        raise ValueError("Submission contains NaN or Inf scores!")

    std = float(np.std(scores))
    if std < 1e-8:
        raise ValueError(f"Submission scores appear constant (std={std:.2e})!")

    min_s, max_s = float(np.min(scores)), float(np.max(scores))
    if strict_prob_range and (min_s < 0.0 or max_s > 1.0):
        raise ValueError(
            f"Scores outside [0, 1]: min={min_s:.6f}, max={max_s:.6f}. "
            "Clip or pass strict_prob_range=False if intentionally using rank scores."
        )

    tie_ratio = top_k_tie_ratio(scores)
    return {
        "n_rows": int(len(sub_df)),
        "mean": float(np.mean(scores)),
        "std": std,
        "min": min_s,
        "p20_cutoff_score": float(np.quantile(scores, 0.80)),
        "max": max_s,
        "top20_tie_ratio": tie_ratio,
    }


def save_submission(
    customer_ids: np.ndarray | pd.Series,
    scores: np.ndarray,
    sample_sub_df: pd.DataFrame,
    output_path: Path,
    strict_prob_range: bool = True,
) -> dict[str, Any]:
    """Create, validate, and write submission CSV."""
    sub_df = pd.DataFrame(
        {
            ID_COL: np.asarray(customer_ids),
            SUBMISSION_SCORE_COL: np.asarray(scores, dtype=np.float64),
        }
    )
    stats = validate_submission(
        sub_df, sample_sub_df, strict_prob_range=strict_prob_range
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(output_path, index=False)
    return stats
