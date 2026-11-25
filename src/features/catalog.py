"""Product catalog diversity, affinity, entropy, and brand/category loyalty features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ID_COL
from src.features.base import FeatureContext


def _shannon_entropy_per_customer(df: pd.DataFrame, col: str) -> pd.Series:
    """Compute Shannon entropy of `col` distribution per customer_id."""
    sub = df[[ID_COL, col]].dropna()
    if len(sub) == 0:
        return pd.Series(dtype=np.float64)
    counts = sub.groupby([ID_COL, col], sort=False).size().rename("cnt")
    totals = counts.groupby(level=0).transform("sum")
    probs = counts / totals
    ent = -(probs * np.log(probs + 1e-12))
    return ent.groupby(level=0).sum()


def _top1_share_per_customer(df: pd.DataFrame, col: str) -> pd.Series:
    """Share of customer's items belonging to their single most frequent value of `col`."""
    sub = df[[ID_COL, col]].dropna()
    if len(sub) == 0:
        return pd.Series(dtype=np.float64)
    counts = sub.groupby([ID_COL, col], sort=False).size()
    max_cnt = counts.groupby(level=0).max()
    tot_cnt = counts.groupby(level=0).sum()
    return max_cnt / tot_cnt


class CatalogAffinityFeatureBlock:
    name = "catalog"

    def build(self, ctx: FeatureContext) -> pd.DataFrame:
        items = ctx.orders
        customers = pd.Index(ctx.targets[ID_COL].unique(), name=ID_COL)
        if len(items) == 0:
            return pd.DataFrame(index=customers)

        feats = pd.DataFrame(index=customers)
        grp = items.groupby(ID_COL, sort=False)
        n_items = grp["product_id"].count()

        for col in ("product_id", "brand", "category", "category2", "gender_product"):
            if col not in items.columns:
                continue
            nunique = grp[col].nunique(dropna=True)
            feats[f"n_unique_{col}"] = nunique
            feats[f"repeat_ratio_{col}"] = 1.0 - (nunique / np.maximum(n_items, 1))

        for col in ("brand", "category", "category2", "gender_product"):
            if col not in items.columns:
                continue
            feats[f"entropy_{col}"] = _shannon_entropy_per_customer(items, col)
            feats[f"top1_share_{col}"] = _top1_share_per_customer(items, col)

        # Gender product mix shares (e.g. WOMEN / MEN / KIDS / UNISEX)
        if "gender_product" in items.columns:
            gp = items[[ID_COL, "gender_product"]].dropna()
            if len(gp) > 0:
                ct = pd.crosstab(gp[ID_COL], gp["gender_product"], normalize="index")
                for gcol in sorted(ct.columns):
                    safe_name = str(gcol).lower().replace(" ", "_")
                    feats[f"gender_share_{safe_name}"] = ct[gcol].reindex(
                        customers, fill_value=0.0
                    )

        # Recent 180d vs historical brand diversity
        recent = items.loc[items["days_before_cutoff"] <= 180]
        if len(recent) > 0 and "brand" in recent.columns:
            r_grp = recent.groupby(ID_COL, sort=False)
            feats["n_unique_brand_180d"] = (
                r_grp["brand"].nunique(dropna=True).reindex(customers, fill_value=0)
            )
            feats["n_unique_category_180d"] = (
                r_grp["category"].nunique(dropna=True).reindex(customers, fill_value=0)
            )

        return feats
