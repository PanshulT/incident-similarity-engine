"""Gower and sparse structured distance utilities."""

import logging
import numpy as np
import pandas as pd
import gower

from app.config import FEATURE_COLUMNS, CAT_FEATURES, NUM_FEATURES, CAT_MASK

logger = logging.getLogger(__name__)

MISSING_STRINGS = {"", "unknown", "none", "null", "nan", "-", "na", "n/a"}


def compute_gower_distances(
    query_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
    weight_array: np.ndarray,
) -> np.ndarray:
    """
    Compute weighted Gower distance between a query row and the entire corpus.

    Args:
        query_df: Single-row DataFrame with FEATURE_COLUMNS.
        corpus_df: Multi-row DataFrame with FEATURE_COLUMNS.
        weight_array: Array of weights per feature.

    Returns:
        1-D array of distances (0 = identical, 1 = maximally different).
    """
    distances = gower.gower_matrix(
        query_df,
        corpus_df,
        cat_features=CAT_MASK,
        weight=weight_array,
    )[0]

    distances = np.nan_to_num(distances, nan=1.0)
    return distances


def is_missing_value(value) -> bool:
    """Return True for values that should not participate in sparse scoring."""
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower() in MISSING_STRINGS


def compute_sparse_gower_distances(
    query_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
    weight_array: np.ndarray,
    query_confidences: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute weighted Gower-like distances while ignoring missing query/corpus values.

    Missing and "Unknown" fields do not add distance and do not add match credit.
    Returns distances plus per-record coverage, where coverage is the fraction of
    active query weight that could actually be compared for that candidate.
    """
    query_confidences = query_confidences or {}
    query = query_df.iloc[0]
    n_records = len(corpus_df)
    weighted_distances = np.zeros(n_records, dtype=np.float64)
    used_weights = np.zeros(n_records, dtype=np.float64)
    active_query_weight = 0.0

    for i, col in enumerate(FEATURE_COLUMNS):
        q_val = query[col]
        if is_missing_value(q_val):
            continue

        confidence = float(query_confidences.get(col, 1.0))
        if confidence <= 0:
            continue

        weight = float(weight_array[i]) * confidence
        active_query_weight += weight
        values = corpus_df[col]
        present_mask = ~values.map(is_missing_value).to_numpy()
        if not present_mask.any():
            continue

        if col in NUM_FEATURES:
            numeric_values = pd.to_numeric(values, errors="coerce")
            comparable = present_mask & numeric_values.notna().to_numpy()
            if not comparable.any():
                continue

            q_num = float(q_val)
            candidate_values = numeric_values.to_numpy(dtype=np.float64)
            corpus_range = np.nanmax(candidate_values[comparable]) - np.nanmin(candidate_values[comparable])
            if corpus_range <= 0:
                distances = np.zeros(n_records, dtype=np.float64)
            else:
                distances = np.abs(candidate_values - q_num) / corpus_range
                distances = np.clip(distances, 0.0, 1.0)
            weighted_distances[comparable] += distances[comparable] * weight
            used_weights[comparable] += weight
        elif col in CAT_FEATURES:
            q_norm = str(q_val).strip().lower()
            distances = values.astype(str).str.strip().str.lower().ne(q_norm).astype(float).to_numpy()
            weighted_distances[present_mask] += distances[present_mask] * weight
            used_weights[present_mask] += weight

    distances = np.ones(n_records, dtype=np.float64)
    comparable = used_weights > 0
    distances[comparable] = weighted_distances[comparable] / used_weights[comparable]

    if active_query_weight > 0:
        coverage = used_weights / active_query_weight
    else:
        coverage = np.zeros(n_records, dtype=np.float64)

    return np.nan_to_num(distances, nan=1.0), np.clip(coverage, 0.0, 1.0)
