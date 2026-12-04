"""Evaluate T18's fixed blend and residual stack with month-held-out meta-models.

The base predictions are frozen artifacts from the original five-fold CV.
LOMO isolates labels at the calibration and residual stages.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATE_COL, ID_COL, PATHS, TARGET_COL
from src.data import load_raw_data
from src.features.registry import build_feature_matrix
from src.metrics import evaluate_predictions
from src.submission import save_submission, validate_submission


FAMILIES = (
    ("lgb_v18_l31_ms3_v1", "lgb_v18_l63_ms3_v1", "lgb_v18_clean_l31_ms3_v1"),
    ("stage2_top45_v18_ms3_v1", "stage2_top35_v18_ms3_v1"),
    ("cat_v18_ms3_v1", "cat_v18_d7_ms3_v1"),
    ("xgb_v18_ms3_v1", "xgb_v18_clean_ms3_v1"),
)
ANCHORS = (
    "lgb_v17_l31_ms3_v1", "stage2_top45_v17_ms3_v1",
    "xgb_v17_ms3_v1", "stage2_top35_v17_ms3_v1",
)
RUNS = tuple(run for family in FAMILIES for run in family) + ANCHORS
BASE_FEATURE_BLOCKS = (
    "rfm", "temporal", "catalog", "sessions_core", "pricing_category",
    "tempo_cycles", "cat_cycles", "cat_seq",
)
REGIME_COLUMNS = (
    "ov_ncat_last2", "ov_ncat_before_last3", "ov_ncat_before_last2", "ov_ncat_mid",
    "ov_n_cats_ge2", "ov_n_cats_ge3", "ov_dom_cat_cnt", "ov_second_cat_cnt",
    "ov_min_cat_cnt", "ov_last_cat_cnt", "ov_first_cat_cnt", "ov_first_is_dom",
    "ov_max_run_at_head", "ov_max_run_dist_tail", "ov_p_div_g", "ov_abs_p45",
    "ov_n5_2_2_act", "ov_last3_eq3_act", "ov_b3_is1_last3_2_act",
)
RESIDUAL_PARAMS = {
    "objective": "binary", "num_leaves": 7, "min_child_samples": 80,
    "reg_lambda": 20.0, "learning_rate": 0.02, "subsample": 0.8,
    "subsample_freq": 1, "colsample_bytree": 0.7, "n_jobs": 6, "verbosity": -1,
}
SEEDS = (42, 1024, 2026)
TREE_COUNTS = (40, 50, 60)
T18_WEIGHT = 0.85


@dataclass(frozen=True)
class StackInputs:
    offset: np.ndarray
    features: pd.DataFrame


def _platt_logits(train: np.ndarray, y: np.ndarray, score: np.ndarray) -> np.ndarray:
    calibrated = np.empty(score.shape, dtype=np.float64)
    for column in range(train.shape[1]):
        model = LogisticRegression(C=1e4).fit(train[:, column:column + 1], y)
        calibrated[:, column] = model.decision_function(score[:, column:column + 1])
    return calibrated


def _month_folds(dates: np.ndarray):
    for month in np.unique(dates):
        held = dates == month
        yield np.flatnonzero(~held), np.flatnonzero(held)


def _stack_inputs(calibrated: np.ndarray, regime: pd.DataFrame) -> StackInputs:
    columns = {run: i for i, run in enumerate(RUNS)}
    family_logits = np.column_stack([
        calibrated[:, [columns[run] for run in family]].mean(axis=1) for family in FAMILIES
    ])
    anchor_logits = calibrated[:, [columns[run] for run in ANCHORS]].mean(axis=1)
    offset = T18_WEIGHT * family_logits.mean(axis=1) + (1 - T18_WEIGHT) * anchor_logits
    lgb_logit, stage2, cat, xgb = family_logits.T
    features = regime.loc[:, list(REGIME_COLUMNS)].assign(
        std_logit=family_logits.std(axis=1).astype(np.float32),
        lgb_minus_cat=(lgb_logit - cat).astype(np.float32),
        xgb_minus_cat=(xgb - cat).astype(np.float32),
        stage2_minus_lgb=(stage2 - lgb_logit).astype(np.float32),
    )
    return StackInputs(offset, features)


def _calibrated_inputs(
    train: np.ndarray, y: np.ndarray, dates: np.ndarray, train_regime: pd.DataFrame,
    score: np.ndarray, score_regime: pd.DataFrame,
) -> tuple[StackInputs, StackInputs]:
    # Cross-fit the residual training offsets inside the current training slice.
    # In inner validation only one month remains, so split its customers.
    if np.unique(dates).size > 1:
        folds = _month_folds(dates)
    else:
        n_splits = min(5, int(np.bincount(y, minlength=2).min()))
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEEDS[0]).split(train, y)
    cross_fitted = np.empty(train.shape, dtype=np.float64)
    for fit, hold in folds:
        cross_fitted[hold] = _platt_logits(train[fit], y[fit], train[hold])
    return (
        _stack_inputs(cross_fitted, train_regime),
        _stack_inputs(_platt_logits(train, y, score), score_regime),
    )


def _residual_scores(
    train: StackInputs, y: np.ndarray, score: StackInputs, counts: tuple[int, ...],
) -> dict[int, np.ndarray]:
    predictions = {count: np.zeros(len(score.offset), dtype=np.float64) for count in counts}
    for seed in SEEDS:
        model = lgb.LGBMClassifier(**RESIDUAL_PARAMS, n_estimators=max(counts), random_state=seed)
        model.fit(train.features, y, init_score=train.offset)
        for count in counts:
            correction = model.predict(score.features, raw_score=True, num_iteration=count)
            predictions[count] += expit(score.offset + correction) / len(SEEDS)
    return predictions


def _select_tree_count(
    train: np.ndarray, y: np.ndarray, dates: np.ndarray, regime: pd.DataFrame,
) -> int:
    losses = {count: [] for count in TREE_COUNTS}
    for fit, hold in _month_folds(dates):
        inner_train, inner_valid = _calibrated_inputs(
            train[fit], y[fit], dates[fit], regime.iloc[fit], train[hold], regime.iloc[hold],
        )
        for count, prediction in _residual_scores(inner_train, y[fit], inner_valid, TREE_COUNTS).items():
            losses[count].append(log_loss(y[hold], prediction, labels=[0, 1]))
    return min(TREE_COUNTS, key=lambda count: (np.mean(losses[count]), count))


def _fit_stack_split(
    train: np.ndarray, y: np.ndarray, dates: np.ndarray, train_regime: pd.DataFrame,
    score: np.ndarray, score_regime: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, int]:
    count = _select_tree_count(train, y, dates, train_regime)
    train_inputs, score_inputs = _calibrated_inputs(train, y, dates, train_regime, score, score_regime)
    stacked = _residual_scores(train_inputs, y, score_inputs, (count,))[count]
    return expit(score_inputs.offset), stacked, count


def evaluate_lomo(
    logits: np.ndarray, y: np.ndarray, dates: np.ndarray, regime: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    if np.unique(dates).size < 3:
        raise ValueError("Nested month-held-out validation requires at least three scoring months.")
    blend = np.empty(len(y), dtype=np.float64)
    stacked = np.empty_like(blend)
    counts = {}
    for fit, hold in _month_folds(dates):
        blend[hold], stacked[hold], count = _fit_stack_split(
            logits[fit], y[fit], dates[fit], regime.iloc[fit], logits[hold], regime.iloc[hold],
        )
        counts[str(dates[hold[0]])] = count
    return blend, stacked, counts


def _load_logits(directory: Path, expected_rows: int) -> np.ndarray:
    scores = []
    for run in RUNS:
        prediction = np.load(directory / f"{run}.npy")
        if prediction.shape != (expected_rows,) or not np.isfinite(prediction).all():
            raise ValueError(f"{run} has invalid predictions in {directory}.")
        scores.append(logit(np.clip(prediction, 1e-6, 1 - 1e-6)))
    return np.column_stack(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-cache", action="store_true", help="Reuse the base F_V18 feature cache.")
    parser.add_argument("--submit", action="store_true", help="Write both validated submissions and scores.")
    args = parser.parse_args()

    data = load_raw_data()
    y = data.train[TARGET_COL].to_numpy(dtype=np.int64)
    dates = data.train[DATE_COL].dt.strftime("%Y-%m-%d").to_numpy()
    oof_logits = _load_logits(PATHS.oof_dir, len(data.train))
    train, _ = build_feature_matrix(
        data.train, data.orders, data.products, BASE_FEATURE_BLOCKS,
        cache_tag="train", use_cache=args.use_cache,
    )
    train_regime = train.loc[:, list(REGIME_COLUMNS)].copy()
    del train
    oof_a, oof_b, counts = evaluate_lomo(oof_logits, y, dates, train_regime)
    candidates = ("sub_v18_clean_bal", "sub_v18_stack_l2")
    report = {
        "anchors": ANCHORS,
        "weights": {
            run: T18_WEIGHT / len(FAMILIES) / len(family) for family in FAMILIES for run in family
        } | dict.fromkeys(ANCHORS, (1 - T18_WEIGHT) / len(ANCHORS)),
        "tree_counts_by_holdout": counts,
        "metrics": {
            name: evaluate_predictions(y, score, dates) for name, score in zip(candidates, (oof_a, oof_b))
        },
    }

    if args.submit:
        test_logits = _load_logits(PATHS.preds_dir, len(data.test))
        test, _ = build_feature_matrix(
            data.test, data.orders, data.products, BASE_FEATURE_BLOCKS,
            cache_tag="test", use_cache=args.use_cache,
        )
        test_a, test_b, count = _fit_stack_split(
            oof_logits, y, dates, train_regime, test_logits, test.loc[:, list(REGIME_COLUMNS)],
        )
        report["final_tree_count"] = count
        report["submissions"] = {}
        for name, oof, pred in zip(candidates, (oof_a, oof_b), (test_a, test_b)):
            path = PATHS.submissions_dir / f"{name}.csv"
            save_submission(data.test[ID_COL], pred, data.sample_submission, path)
            stats = validate_submission(pd.read_csv(path), data.sample_submission)
            if stats["top20_tie_ratio"] != 0.0:
                raise ValueError(f"{name} has ties in its top 20%.")
            np.save(PATHS.oof_dir / f"{name}.npy", oof)
            np.save(PATHS.preds_dir / f"{name}.npy", pred)
            report["submissions"][name] = stats
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
