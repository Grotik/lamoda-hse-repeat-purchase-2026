"""Blend saved OOF and test predictions (prob, rank, logit, or cal_logit space)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATE_COL, ID_COL, PATHS, TARGET_COL
from src.metrics import evaluate_predictions
from src.submission import save_submission


def _transform(arr: np.ndarray, mode: str) -> np.ndarray:
    if mode == "prob":
        return arr
    if mode == "rank":
        return rankdata(arr, method="average") / (len(arr) + 1.0)
    if mode == "logit":
        return logit(np.clip(arr, 1e-6, 1.0 - 1e-6))
    raise ValueError(f"Unknown blend mode: {mode}")


def _transform_per_cohort(
    arr: np.ndarray, dates: pd.Series, mode: str
) -> np.ndarray:
    if mode != "rank":
        return _transform(arr, mode)
    out = np.zeros_like(arr, dtype=np.float64)
    for dt in dates.unique():
        mask = (dates == dt).to_numpy()
        out[mask] = _transform(arr[mask], "rank")
    return out


def _platt_calibrate_lomo(
    oof: np.ndarray, pred: np.ndarray, y: np.ndarray, dates: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """Map raw scores/probabilities into calibrated log-odds using LOMO on OOF."""
    oof_l = logit(np.clip(oof, 1e-6, 1.0 - 1e-6))
    pred_l = logit(np.clip(pred, 1e-6, 1.0 - 1e-6))

    cal_oof = np.zeros_like(oof_l)
    for dt in dates.unique():
        va = (dates == dt).to_numpy()
        tr = ~va
        lr = LogisticRegression(C=1e4).fit(oof_l[tr, None], y[tr])
        cal_oof[va] = lr.decision_function(oof_l[va, None])

    lr_full = LogisticRegression(C=1e4).fit(oof_l[:, None], y)
    cal_pred = lr_full.decision_function(pred_l[:, None])
    return cal_oof, cal_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Blend saved OOF/test predictions.")
    parser.add_argument(
        "--runs",
        required=True,
        help="Comma-separated run_ids present in oof/ and preds/.",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Comma-separated float weights (defaults to equal weights).",
    )
    parser.add_argument(
        "--mode",
        default="prob",
        choices=("prob", "rank", "logit", "cal_logit"),
        help="Blending space (`cal_logit` Platt-calibrates each model into log-odds — ideal for mixing rankers + logloss models).",
    )
    parser.add_argument("--name", default="blend", help="Output submission name.")
    parser.add_argument("--submit", action="store_true", help="Write submission CSV.")
    args = parser.parse_args()

    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    if args.weights:
        weights = np.array([float(w) for w in args.weights.split(",")], dtype=np.float64)
        if len(weights) != len(runs):
            raise ValueError("Number of weights must match number of runs.")
        weights = weights / weights.sum()
    else:
        weights = np.full(len(runs), 1.0 / len(runs), dtype=np.float64)

    train_df = pd.read_csv(PATHS.train_csv)
    test_df = pd.read_csv(PATHS.test_csv)
    sample_sub = pd.read_csv(PATHS.sample_submission_csv)
    y_train = train_df[TARGET_COL].to_numpy(dtype=np.int64)
    dates_train = train_df[DATE_COL].astype(str)

    oof_blend = np.zeros(len(train_df), dtype=np.float64)
    test_blend = np.zeros(len(test_df), dtype=np.float64)

    for run_id, w in zip(runs, weights):
        oof = np.load(PATHS.oof_dir / f"{run_id}.npy")
        pred = np.load(PATHS.preds_dir / f"{run_id}.npy")
        m = evaluate_predictions(y_train, oof, scoring_dates=dates_train)
        print(f"  {run_id:30s} w={w:.3f} | mean_monthly_ap20={m['mean_monthly_ap20']:.6f}")
        if args.mode == "cal_logit":
            c_oof, c_pred = _platt_calibrate_lomo(oof, pred, y_train, dates_train)
            oof_blend += w * c_oof
            test_blend += w * c_pred
        else:
            oof_blend += w * _transform_per_cohort(oof, dates_train, args.mode)
            test_blend += w * _transform(pred, args.mode)

    if args.mode in ("logit", "cal_logit"):
        oof_blend = expit(oof_blend)
        test_blend = expit(test_blend)

    bm = evaluate_predictions(y_train, oof_blend, scoring_dates=dates_train)
    print("\n=== BLEND RESULTS ===")
    print(f"mode:              {args.mode}")
    print(f"mean_monthly_ap20: {bm['mean_monthly_ap20']:.6f}")
    print(f"per_date_ap20:     {bm['per_date_ap20']}")
    print(f"ap20_pooled:       {bm['ap20_pooled']:.6f}")
    print(f"p20_pooled:        {bm['p20_pooled']:.6f}")
    print(f"roc_auc:           {bm['roc_auc']:.6f}")
    print(f"pr_auc:            {bm['pr_auc']:.6f}")
    if "logloss" in bm:
        print(f"logloss:           {bm['logloss']:.6f}")

    if args.submit:
        out_path = PATHS.submissions_dir / f"{args.name}.csv"
        save_submission(test_df[ID_COL], test_blend, sample_sub, out_path)
        print(f"Validated blend submission saved to: {out_path}")


if __name__ == "__main__":
    main()
