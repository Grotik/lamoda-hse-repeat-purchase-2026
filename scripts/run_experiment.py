"""CLI entrypoint to run a feature+model experiment, evaluate, log, and submit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATE_COL, ID_COL, N_FOLDS, PATHS, RANDOM_SEED
from src.data import load_raw_data
from src.experiment import run_experiment
from src.features.infold import InFoldCatalogTransformer
from src.features.infold_basket import InFoldBasketSequenceTransformer
from src.features.infold_pair import InFoldCategoryPairTransformer
from src.features.registry import build_feature_matrix, list_feature_blocks
from src.models.registry import list_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CV + temporal validation experiment for Lamoda HSE 2026."
    )
    parser.add_argument("--name", required=True, help="Unique run_id for logs & artifacts.")
    parser.add_argument(
        "--model",
        default="lightgbm",
        choices=list_models(),
        help="Model family to train.",
    )
    parser.add_argument(
        "--features",
        default="rfm,temporal,catalog",
        help=f"Comma-separated feature blocks. Available: {','.join(list_feature_blocks())}",
    )
    parser.add_argument(
        "--params",
        default="{}",
        help="JSON dict of model hyperparameter overrides.",
    )
    parser.add_argument("--folds", type=int, default=N_FOLDS, help="Number of CV folds.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed.")
    parser.add_argument(
        "--seeds",
        default="",
        help="Optional comma-separated seeds for multi-seed bagging (e.g. 42,1024,2026).",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Cache built feature matrices in cache/.",
    )
    parser.add_argument(
        "--skip-temporal",
        action="store_true",
        help="Skip March temporal holdout check.",
    )
    parser.add_argument(
        "--infold-catalog", action="store_true",
        help="Add fold-local smoothed target encoding and catalog TF-IDF/SVD features.",
    )
    parser.add_argument(
        "--infold-pair", action="store_true",
        help="Add fold-local customer-category pair model features.",
    )
    parser.add_argument(
        "--infold-basket", action="store_true",
        help="Add fold-local basket sequence model features.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--select-top-k", type=int,
        help="Keep K features per fold by training-only LightGBM gain, including all native categories.",
    )
    selection.add_argument(
        "--drop-zero-gain", action="store_true",
        help="Keep positive-gain features and all native categories using training rows in each fold.",
    )
    parser.add_argument(
        "--sample-weight-power", type=float, metavar="ALPHA",
        help="Weight training rows by (0.20 + clipped fold-local pair score) to this positive power.",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Generate and validate submission CSV in submissions/<name>.csv.",
    )
    parser.add_argument("--notes", default="", help="Hypothesis / notes for experiments/log.csv.")
    args = parser.parse_args()
    if args.select_top_k is not None and args.select_top_k < 1:
        parser.error("--select-top-k must be positive.")
    return args


def main() -> None:
    args = parse_args()
    blocks = [b.strip() for b in args.features.split(",") if b.strip()]
    model_params = json.loads(args.params)

    print(f"[1/3] Loading raw data from {PATHS.data_dir} ...")
    ds = load_raw_data(PATHS)

    print(f"[2/3] Building features {blocks} ...")
    X_train, tr_meta = build_feature_matrix(
        targets_df=ds.train,
        orders_df=ds.orders,
        products_df=ds.products,
        block_names=blocks,
        cache_tag="train",
        use_cache=args.use_cache,
    )
    X_test, te_meta = build_feature_matrix(
        targets_df=ds.test,
        orders_df=ds.orders,
        products_df=ds.products,
        block_names=blocks,
        cache_tag="test",
        use_cache=args.use_cache,
    )
    print(f"      X_train={X_train.shape}, X_test={X_test.shape}")
    if not tr_meta.get("cache_hit"):
        print("      Train lag audit:", tr_meta["audit"])
    if not te_meta.get("cache_hit"):
        print("      Test lag audit: ", te_meta["audit"])

    seed_list = (
        [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.seeds
        else None
    )
    infold_catalog = None
    infold_pair = None
    infold_basket = None
    if args.infold_catalog or args.infold_pair or args.infold_basket:
        keys = [ID_COL, DATE_COL]
        all_targets = pd.concat([ds.train[keys], ds.test[keys]], ignore_index=True)
        if args.infold_catalog:
            infold_catalog = InFoldCatalogTransformer(all_targets, ds.orders, ds.products)
        if args.infold_pair:
            infold_pair = InFoldCategoryPairTransformer(
                all_targets, ds.orders, ds.products,
                cache_dir=PATHS.cache_dir / "infold_pair" if args.use_cache else None,
            )
        if args.infold_basket:
            infold_basket = InFoldBasketSequenceTransformer(
                all_targets, ds.orders, ds.products,
                cache_dir=PATHS.cache_dir / "infold_basket" if args.use_cache else None,
            )

    print(f"[3/3] Running {args.folds}-fold CV + temporal check with model={args.model} (seeds={seed_list or [args.seed]}) ...")
    res = run_experiment(
        run_id=args.name,
        train_df=ds.train,
        test_df=ds.test,
        sample_sub_df=ds.sample_submission,
        X_train=X_train,
        X_test=X_test,
        model_name=args.model,
        model_params=model_params,
        feature_blocks=blocks,
        n_splits=args.folds,
        seed=args.seed,
        seeds=seed_list,
        run_temporal_check=not args.skip_temporal,
        make_submission=args.submit,
        notes=args.notes,
        paths=PATHS,
        infold_catalog=infold_catalog,
        infold_pair=infold_pair,
        infold_basket=infold_basket,
        select_top_k=args.select_top_k,
        drop_zero_gain=args.drop_zero_gain,
        sample_weight_power=args.sample_weight_power,
    )

    print("\n=== RESULTS ===")
    print(f"run_id:            {res.run_id}")
    print(f"mean_monthly_ap20: {res.cv_metrics['mean_monthly_ap20']:.6f}")
    print(f"per_date_ap20:     {res.cv_metrics.get('per_date_ap20')}")
    print(f"temporal_mar_ap20: {res.temporal_mar_ap20}")
    print(f"ap20_pooled:       {res.cv_metrics['ap20_pooled']:.6f}")
    print(f"p20_pooled:        {res.cv_metrics['p20_pooled']:.6f}")
    print(f"roc_auc:           {res.cv_metrics['roc_auc']:.6f}")
    print(f"pr_auc:            {res.cv_metrics['pr_auc']:.6f}")
    print(f"top20_tie_ratio:   {res.cv_metrics['top20_tie_ratio']:.6f}")
    if res.feature_importance is not None:
        print("\nTop 15 features:")
        print(res.feature_importance.head(15).to_string())
    if res.submission_path is not None:
        print(f"\nValidated submission written to: {res.submission_path}")


if __name__ == "__main__":
    main()
