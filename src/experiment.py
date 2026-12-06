"""End-to-end experiment runner with CV, temporal holdout, artifact saving, and logging."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATE_COL,
    ID_COL,
    N_FOLDS,
    PATHS,
    PipelinePaths,
    RANDOM_SEED,
    TARGET_COL,
    TEMPORAL_VAL_DATE,
)
from src.features.infold import InFoldCatalogTransformer
from src.features.infold_basket import InFoldBasketSequenceTransformer
from src.features.infold_pair import InFoldCategoryPairTransformer
from src.metrics import ap_at_k, evaluate_predictions
from src.models.gbdt import LightGBMModel
from src.models.registry import create_model
from src.submission import save_submission
from src.validation import make_stratified_cohort_folds, make_temporal_holdout_split


LOG_COLUMNS = [
    "timestamp",
    "run_id",
    "model",
    "feature_blocks",
    "n_features",
    "mean_monthly_ap20",
    "jan_ap20",
    "feb_ap20",
    "mar_ap20",
    "temporal_mar_ap20",
    "ap20_pooled",
    "p20_pooled",
    "roc_auc",
    "pr_auc",
    "logloss",
    "top20_tie_ratio",
    "notes",
]


@dataclass
class ExperimentResult:
    run_id: str
    cv_metrics: dict[str, Any]
    temporal_mar_ap20: float | None
    oof_preds: np.ndarray
    test_preds: np.ndarray
    feature_importance: pd.Series | None
    submission_path: Path | None


def _detect_cat_cols(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if isinstance(df[c].dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(df[c])
        or pd.api.types.is_string_dtype(df[c])
    ]


def append_experiment_log(row: dict[str, Any], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_COLUMNS})


def _with_fold_features(base: pd.DataFrame, added: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([base, added.set_axis(base.index)], axis=1, verify_integrity=True)


def _select_fold_features(
    X_train: pd.DataFrame, y_train: np.ndarray, cat_cols: list[str], top_k: int | None, seed: int,
) -> list[str]:
    """Keep top-K or positive-gain features using only the outer training rows."""
    if top_k is not None:
        if top_k < len(cat_cols):
            raise ValueError("select_top_k must accommodate all categorical features.")
        if top_k >= X_train.shape[1]:
            return list(X_train.columns)

    rows = np.arange(len(X_train))
    try:
        fit, stop = train_test_split(rows, test_size=1 / 8, stratify=y_train, random_state=seed)
    except ValueError:
        # Tiny folds can lack enough members of each class for a stratified split.
        fit, stop = rows, np.empty(0, dtype=np.intp)
    selector = LightGBMModel(
        {
            "num_leaves": 63, "learning_rate": 0.025, "min_child_samples": 50,
            "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0,
            "n_estimators": 1500, "early_stopping_rounds": 80, "n_jobs": 6,
        },
        seed=seed,
    )
    selector.fit(
        X_train.iloc[fit], y_train[fit],
        X_val=X_train.iloc[stop] if stop.size else None,
        y_val=y_train[stop] if stop.size else None,
        cat_cols=cat_cols,
    )
    gain = selector.get_feature_importance(list(X_train.columns))
    assert gain is not None
    if top_k is None:
        numeric = gain.index[gain.gt(0)]
    else:
        ranked = gain.reindex(X_train.columns).sort_values(ascending=False, kind="stable").index
        numeric = ranked.drop(cat_cols)[:top_k - len(cat_cols)]
    selected = set(cat_cols) | set(numeric)
    if not selected:
        raise ValueError("drop_zero_gain left no features with positive gain or native categories.")
    return [column for column in X_train.columns if column in selected]


def _ranking_fit_kwargs(
    model_name: str, dates: pd.Series, tr_idx: np.ndarray, va_idx: np.ndarray
) -> dict[str, pd.Series]:
    if model_name not in {"lgb_rank", "xgb_rank", "cat_rank"}:
        return {}
    return {"scoring_dates": dates.iloc[tr_idx], "val_scoring_dates": dates.iloc[va_idx]}


def _sample_weight_fit_kwargs(X_tr: pd.DataFrame, alpha: float | None) -> dict[str, np.ndarray]:
    if alpha is None:
        return {}
    if "mp_pair_p_mean" not in X_tr.columns:
        raise ValueError("sample_weight_power requires mp_pair_p_mean in the training fold.")
    p = X_tr["mp_pair_p_mean"].fillna(0.34).to_numpy(dtype=np.float64)
    base = 0.20 + np.clip(p, 0.01, 0.99)
    # Scaling the base by its maximum cancels in normalization and avoids overflow.
    weight = (base / base.max()) ** alpha
    return {"sample_weight": weight / weight.mean()}


def run_experiment(
    run_id: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_sub_df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    model_name: str = "lightgbm",
    model_params: dict[str, Any] | None = None,
    feature_blocks: list[str] | None = None,
    n_splits: int = N_FOLDS,
    seed: int = RANDOM_SEED,
    seeds: list[int] | None = None,
    run_temporal_check: bool = True,
    temporal_val_date: str = TEMPORAL_VAL_DATE,
    make_submission: bool = False,
    notes: str = "",
    paths: PipelinePaths = PATHS,
    infold_catalog: InFoldCatalogTransformer | None = None,
    infold_pair: InFoldCategoryPairTransformer | None = None,
    infold_basket: InFoldBasketSequenceTransformer | None = None,
    select_top_k: int | None = None,
    drop_zero_gain: bool = False,
    sample_weight_power: float | None = None,
) -> ExperimentResult:
    """Run 5-fold stratified cohort CV + temporal holdout, save OOF/preds, and log."""
    if select_top_k is not None and select_top_k < 1:
        raise ValueError("select_top_k must be positive.")
    if drop_zero_gain and select_top_k is not None:
        raise ValueError("drop_zero_gain and select_top_k are mutually exclusive.")
    if sample_weight_power is not None:
        if not np.isfinite(sample_weight_power) or sample_weight_power <= 0:
            raise ValueError("sample_weight_power must be finite and positive.")
        if model_name not in {"lightgbm", "catboost", "xgboost"}:
            raise ValueError("sample_weight_power requires lightgbm, catboost, or xgboost.")
    select_features = drop_zero_gain or select_top_k is not None
    paths.ensure_output_dirs()

    # Align test feature columns strictly to train columns
    X_te = X_test.reindex(columns=X_train.columns, fill_value=0.0)
    y_train = train_df[TARGET_COL].to_numpy(dtype=np.int64)
    dates_train = train_df[DATE_COL]
    cat_cols = _detect_cat_cols(X_train)

    seed_list = list(seeds) if seeds else [seed]

    # 1. Stratified (scoring_date, target) K-Fold CV (with optional multi-seed bagging)
    folds = make_stratified_cohort_folds(train_df, n_splits=n_splits, seed=seed_list[0])
    oof_preds = np.zeros(len(train_df), dtype=np.float64)
    test_preds = np.zeros(len(test_df), dtype=np.float64)
    importances: list[pd.Series] = []
    transformers = {
        name: transformer
        for name, transformer in (
            ("infold_catalog", infold_catalog),
            ("infold_pair", infold_pair),
            ("infold_basket", infold_basket),
        )
        if transformer is not None
    }
    fold_features: dict[tuple[str, int], tuple[pd.DataFrame, ...]] = {}
    selected_columns: dict[int, list[str]] = {}
    feature_names = list(X_train.columns)

    for s in seed_list:
        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            X_tr, X_va, X_fold_test = X_train.iloc[tr_idx], X_train.iloc[va_idx], X_te
            for name, transformer in transformers.items():
                key = (name, fold_idx)
                if key not in fold_features:
                    fold_features[key] = transformer.build_fold(
                        train_df[ID_COL].iloc[tr_idx], y_train[tr_idx],
                        train_df[ID_COL].iloc[va_idx], test_df[ID_COL],
                    )
                added_tr, added_va, added_test = fold_features[key]
                X_tr = _with_fold_features(X_tr, added_tr)
                X_va = _with_fold_features(X_va, added_va)
                X_fold_test = _with_fold_features(X_fold_test, added_test)
            weight_kwargs = _sample_weight_fit_kwargs(X_tr, sample_weight_power)
            if select_features:
                if fold_idx not in selected_columns:
                    selected_columns[fold_idx] = _select_fold_features(
                        X_tr, y_train[tr_idx], cat_cols, select_top_k, seed_list[0],
                    )
                columns = selected_columns[fold_idx]
                X_tr, X_va, X_fold_test = X_tr[columns], X_va[columns], X_fold_test[columns]
            feature_names = list(X_tr.columns)
            model = create_model(model_name, params=model_params, seed=s + fold_idx)
            model.fit(
                X_tr,
                y_train[tr_idx],
                X_val=X_va,
                y_val=y_train[va_idx],
                cat_cols=cat_cols,
                **weight_kwargs,
                **_ranking_fit_kwargs(model_name, dates_train, tr_idx, va_idx),
            )
            oof_preds[va_idx] += model.predict_proba(X_va) / len(seed_list)
            test_preds += model.predict_proba(X_fold_test) / (n_splits * len(seed_list))

            imp = model.get_feature_importance(feature_names)
            if imp is not None:
                importances.append(imp)

    cv_metrics = evaluate_predictions(y_train, oof_preds, scoring_dates=dates_train)

    # 2. Temporal Holdout (train on Jan+Feb -> val on Mar)
    temporal_mar_ap20: float | None = None
    if run_temporal_check and pd.to_datetime(dates_train).nunique() >= 2:
        tr_t_idx, va_t_idx = make_temporal_holdout_split(
            train_df, val_date=temporal_val_date
        )
        t_preds = np.zeros(len(va_t_idx), dtype=np.float64)
        X_tr, X_va = X_train.iloc[tr_t_idx], X_train.iloc[va_t_idx]
        for transformer in transformers.values():
            added_tr, added_va = transformer.build_fold(
                train_df[ID_COL].iloc[tr_t_idx], y_train[tr_t_idx], train_df[ID_COL].iloc[va_t_idx]
            )
            X_tr = _with_fold_features(X_tr, added_tr)
            X_va = _with_fold_features(X_va, added_va)
        weight_kwargs = _sample_weight_fit_kwargs(X_tr, sample_weight_power)
        if select_features:
            columns = _select_fold_features(X_tr, y_train[tr_t_idx], cat_cols, select_top_k, seed_list[0])
            X_tr, X_va = X_tr[columns], X_va[columns]
        for s in seed_list:
            t_model = create_model(model_name, params=model_params, seed=s)
            t_model.fit(
                X_tr,
                y_train[tr_t_idx],
                X_val=X_va,
                y_val=y_train[va_t_idx],
                cat_cols=cat_cols,
                **weight_kwargs,
                **_ranking_fit_kwargs(model_name, dates_train, tr_t_idx, va_t_idx),
            )
            t_preds += t_model.predict_proba(X_va) / len(seed_list)
        temporal_mar_ap20 = ap_at_k(y_train[va_t_idx], t_preds)

    # 3. Save OOF and test predictions for ensembling
    np.save(paths.oof_dir / f"{run_id}.npy", oof_preds)
    np.save(paths.preds_dir / f"{run_id}.npy", test_preds)

    mean_imp: pd.Series | None = None
    if importances:
        importance = pd.concat(importances, axis=1)
        if select_features:
            importance = importance.fillna(0.0)
        mean_imp = importance.mean(axis=1).sort_values(ascending=False)
        mean_imp.to_csv(paths.experiments_dir / f"{run_id}_importance.csv", header=True)

    # 4. Log structured experiment row
    per_date = cv_metrics.get("per_date_ap20", {})
    n_features = len(feature_names)
    selection_note = f"select_top_k={select_top_k}" if select_top_k is not None else ""
    if drop_zero_gain:
        n_features = sum(map(len, selected_columns.values())) / len(selected_columns)
        selection_note = "drop_zero_gain=True"
    weight_note = f"sample_weight_power={sample_weight_power}" if sample_weight_power is not None else ""
    log_row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "model": model_name,
        "feature_blocks": ",".join([*(feature_blocks or []), *transformers]),
        "n_features": n_features,
        "mean_monthly_ap20": round(cv_metrics["mean_monthly_ap20"], 6),
        "jan_ap20": round(per_date.get("2022-01-01", float("nan")), 6)
        if "2022-01-01" in per_date
        else "",
        "feb_ap20": round(per_date.get("2022-02-01", float("nan")), 6)
        if "2022-02-01" in per_date
        else "",
        "mar_ap20": round(per_date.get("2022-03-01", float("nan")), 6)
        if "2022-03-01" in per_date
        else "",
        "temporal_mar_ap20": round(temporal_mar_ap20, 6)
        if temporal_mar_ap20 is not None
        else "",
        "ap20_pooled": round(cv_metrics["ap20_pooled"], 6),
        "p20_pooled": round(cv_metrics["p20_pooled"], 6),
        "roc_auc": round(cv_metrics["roc_auc"], 6),
        "pr_auc": round(cv_metrics["pr_auc"], 6),
        "logloss": round(cv_metrics["logloss"], 6) if "logloss" in cv_metrics else "",
        "top20_tie_ratio": round(cv_metrics["top20_tie_ratio"], 6),
        "notes": ", ".join(filter(None, (notes, selection_note, weight_note))),
    }
    append_experiment_log(log_row, paths.experiments_dir / "log.csv")

    # 5. Optional validated submission
    sub_path: Path | None = None
    if make_submission:
        sub_path = paths.submissions_dir / f"{run_id}.csv"
        save_submission(
            customer_ids=test_df[ID_COL],
            scores=test_preds,
            sample_sub_df=sample_sub_df,
            output_path=sub_path,
        )

    return ExperimentResult(
        run_id=run_id,
        cv_metrics=cv_metrics,
        temporal_mar_ap20=temporal_mar_ap20,
        oof_preds=oof_preds,
        test_preds=test_preds,
        feature_importance=mean_imp,
        submission_path=sub_path,
    )
