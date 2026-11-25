"""Fold-local target encoding and catalog embeddings from cutoff-filtered items."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from src.config import DATE_COL, ID_COL, LAG_DAYS, RANDOM_SEED
from src.data import prepare_customer_orders
from src.features.base import build_order_baskets
from src.features.catalog_deep import last_basket_item_mask, most_frequent_item_value


EMBEDDING_DIMS = {"category2": 12, "brand": 16}
ENCODING_STRENGTHS = {
    "top1_brand": 50.0,
    "last_brand": 50.0,
    "top1_category2": 30.0,
    "last_category2": 30.0,
}


def _item_tokens(document: list[str]) -> list[str]:
    return document


def _smoothed_lookup(
    values: pd.Series, labels: np.ndarray, strength: float
) -> tuple[pd.Series, float]:
    prior = float(labels.mean())
    totals = pd.Series(labels).groupby(values.reset_index(drop=True), sort=False).agg(["sum", "size"])
    return (totals["sum"] + strength * prior) / (totals["size"] + strength), prior


class InFoldCatalogTransformer:
    """Prepare per-customer inputs once and fit a separate transformer for each split."""

    def __init__(self, targets: pd.DataFrame, orders: pd.DataFrame, products: pd.DataFrame) -> None:
        targets = targets[[ID_COL, DATE_COL]]
        cutoff_items, _ = prepare_customer_orders(
            targets, orders, products[["product_id", *EMBEDDING_DIMS]]
        )
        baskets = build_order_baskets(cutoff_items)
        last_items = cutoff_items.loc[last_basket_item_mask(cutoff_items, baskets)]
        self._identity = pd.DataFrame(index=pd.Index(targets[ID_COL], name=ID_COL))
        for key in EMBEDDING_DIMS:
            self._identity[f"top1_{key}"] = most_frequent_item_value(cutoff_items, key)
            self._identity[f"last_{key}"] = most_frequent_item_value(last_items, key)

        # One basis serves the whole fold. Its history ends at the earliest scoring cutoff.
        earliest_cutoff = pd.to_datetime(targets[DATE_COL]).min() - pd.Timedelta(days=LAG_DAYS)
        fit_items = cutoff_items.loc[cutoff_items["order_date"].le(earliest_cutoff)]
        self._fit_documents = self._documents_by_customer(fit_items)
        self._documents = self._documents_by_customer(cutoff_items)

    @staticmethod
    def _documents_by_customer(items: pd.DataFrame) -> dict[str, dict]:
        return {
            key: items.dropna(subset=[key]).groupby(ID_COL, sort=False)[key].agg(list).to_dict()
            for key in EMBEDDING_DIMS
        }

    def build_fold(
        self, train_ids: pd.Series, y_train: np.ndarray, *score_ids: pd.Series
    ) -> tuple[pd.DataFrame, ...]:
        """Return cross-fitted train features and transformed features for each score split."""
        train_index = pd.Index(train_ids, name=ID_COL)
        indexes = [train_index, *(pd.Index(ids, name=ID_COL) for ids in score_ids)]
        labels = np.asarray(y_train, dtype=np.float64)
        if labels.shape != (len(train_index),) or len(labels) == 0:
            raise ValueError("Catalog transform requires one label per outer training customer.")

        identities = [self._identity.loc[index] for index in indexes]
        output = [pd.DataFrame(index=index) for index in indexes]
        _, class_counts = np.unique(labels, return_counts=True)
        n_splits = min(5, int(class_counts.min()))
        inner_splits = list(
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED).split(labels, labels)
        ) if n_splits >= 2 else []

        for column, strength in ENCODING_STRENGTHS.items():
            train_values = identities[0][column]
            oof = np.zeros(len(labels), dtype=np.float32)
            if not inner_splits and len(labels) > 1:
                oof[:] = (labels.sum() - labels) / (len(labels) - 1)
            for fit_idx, oof_idx in inner_splits:
                lookup, prior = _smoothed_lookup(train_values.iloc[fit_idx], labels[fit_idx], strength)
                oof[oof_idx] = train_values.iloc[oof_idx].map(lookup).fillna(prior)
            output[0][f"te_{column}"] = oof

            lookup, prior = _smoothed_lookup(train_values, labels, strength)
            for frame, values in zip(output[1:], identities[1:]):
                frame[f"te_{column}"] = values[column].map(lookup).fillna(prior).astype(np.float32)

        for key, n_dims in EMBEDDING_DIMS.items():
            embeddings = self._embed(key, train_index, indexes, n_dims)
            columns = [f"svd_{key}_{i:02d}" for i in range(n_dims)]
            for i, embedding in enumerate(embeddings):
                output[i] = output[i].join(pd.DataFrame(embedding, index=indexes[i], columns=columns))
        return tuple(output)

    def _embed(
        self, key: str, train_index: pd.Index, indexes: list[pd.Index], n_dims: int
    ) -> list[np.ndarray]:
        output = [np.zeros((len(index), n_dims), dtype=np.float32) for index in indexes]
        fit_docs = [self._fit_documents[key].get(customer, []) for customer in train_index]
        if len(fit_docs) < 5:
            return output
        vectorizer = TfidfVectorizer(analyzer=_item_tokens, min_df=5, sublinear_tf=True, dtype=np.float32)
        try:
            fit_matrix = vectorizer.fit_transform(fit_docs)
        except ValueError as exc:
            if "empty vocabulary" in str(exc) or "no terms remain" in str(exc):
                return output
            raise

        docs = self._documents[key]
        n_components = min(n_dims, fit_matrix.shape[0], fit_matrix.shape[1] - 1)
        with threadpool_limits(limits=2, user_api="blas"):
            svd = None
            if n_components > 0:
                svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_SEED).fit(fit_matrix)
            for out, index in zip(output, indexes):
                if not len(index):
                    continue
                matrix = vectorizer.transform([docs.get(customer, []) for customer in index])
                transformed = svd.transform(matrix) if svd is not None else matrix.toarray()
                out[:, :transformed.shape[1]] = transformed
        return output
