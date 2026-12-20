"""Incremental cache utilities for enriched fields and embeddings."""

from __future__ import annotations

import hashlib
import json
import logging
import os

import numpy as np
import pandas as pd

from app.config import (
    CACHE_VERSION,
    EMBEDDING_MODEL_NAME,
    EMBEDDINGS_MANIFEST_PATH,
    EMBEDDINGS_PATH,
    ENRICHED_FEATURES_MANIFEST_PATH,
    ENRICHED_FEATURES_PATH,
    EXTRACTION_CONFIDENCE_MIN,
    FEATURE_COLUMNS,
    CAT_FEATURES,
    NUM_FEATURES,
)
from app.engine.canonicalizer import canonicalize_value
from app.engine.gower import is_missing_value

logger = logging.getLogger(__name__)

LAST_CACHE_STATS = {
    "features": {"reused": 0, "computed": 0, "bootstrapped": False},
    "embeddings": {"reused": 0, "computed": 0, "bootstrapped": False},
}


def row_cache_key(record: pd.Series, index: int) -> str:
    """Return a stable row cache key."""
    for col in ("uuid", "inc_id", "seq_id"):
        if col in record.index and not is_missing_value(record[col]):
            return f"{col}:{str(record[col]).strip()}"
    return f"row:{index}"


def row_source_hash(record: pd.Series) -> str:
    """Hash the row contents that drive extraction/search/embedding."""
    payload = [
        [str(col), "" if is_missing_value(record[col]) else str(record[col]).strip()]
        for col in record.index
    ]
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_manifest(df: pd.DataFrame) -> pd.DataFrame:
    """Build a current manifest for the dataframe order."""
    rows = []
    for idx, record in df.iterrows():
        rows.append({
            "cache_key": row_cache_key(record, idx),
            "source_hash": row_source_hash(record),
            "cache_version": CACHE_VERSION,
        })
    return pd.DataFrame(rows)


def _load_manifest(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception as e:
        logger.warning(f"Failed to load cache manifest {path}: {e}")
        return None


def _valid_manifest(manifest: pd.DataFrame | None, extra_columns: tuple[str, ...] = ()) -> bool:
    if manifest is None:
        return False
    required = {"cache_key", "source_hash", "cache_version", *extra_columns}
    return required.issubset(manifest.columns) and (manifest["cache_version"] == CACHE_VERSION).all()


def _build_feature_row(record: pd.Series, extractor) -> tuple[dict, dict]:
    text = record.get("incident_details", "")
    extracted = extractor.extract(str(text)) if not is_missing_value(text) else {}
    row = {}
    extracted_counts = {col: 0 for col in FEATURE_COLUMNS}

    for col in FEATURE_COLUMNS:
        extracted_info = extracted.get(col)
        original_value = record.get(col)
        value = None

        if (
            extracted_info
            and extracted_info.get("confidence", 0.0) >= EXTRACTION_CONFIDENCE_MIN
            and not is_missing_value(extracted_info.get("value"))
        ):
            value = canonicalize_value(col, extracted_info["value"])
            extracted_counts[col] += 1
        elif not is_missing_value(original_value):
            value = canonicalize_value(col, original_value)

        if col in NUM_FEATURES:
            try:
                row[col] = int(value) if value is not None else None
            except (TypeError, ValueError):
                row[col] = None
        else:
            row[col] = str(value).strip() if value is not None else "Unknown"

    return row, extracted_counts


def _normalize_feature_df(feature_df: pd.DataFrame) -> pd.DataFrame:
    feature_df = feature_df[FEATURE_COLUMNS].copy()
    for col in CAT_FEATURES:
        feature_df[col] = feature_df[col].fillna("Unknown").astype(str)
    for col in NUM_FEATURES:
        feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce").astype("Int64")
    return feature_df


def ensure_enriched_features(df: pd.DataFrame, extractor) -> tuple[pd.DataFrame, dict]:
    """Return enriched feature cache, computing only missing/changed rows."""
    current_manifest = build_manifest(df)
    cached_features = None
    old_manifest = _load_manifest(ENRICHED_FEATURES_MANIFEST_PATH)

    if os.path.exists(ENRICHED_FEATURES_PATH):
        try:
            cached_features = pd.read_csv(ENRICHED_FEATURES_PATH)
            if not all(col in cached_features.columns for col in FEATURE_COLUMNS):
                cached_features = None
        except Exception as e:
            logger.warning(f"Failed to load enriched feature cache: {e}")
            cached_features = None

    if cached_features is not None and not _valid_manifest(old_manifest) and len(cached_features) == len(df):
        logger.info("Bootstrapping enriched feature manifest from existing cache")
        current_manifest.to_csv(ENRICHED_FEATURES_MANIFEST_PATH, index=False)
        feature_df = _normalize_feature_df(cached_features)
        counts = {col: int((~feature_df[col].map(is_missing_value)).sum()) for col in FEATURE_COLUMNS}
        LAST_CACHE_STATS["features"] = {
            "reused": len(df),
            "computed": 0,
            "bootstrapped": True,
        }
        return feature_df, counts

    reusable = {}
    if cached_features is not None and _valid_manifest(old_manifest) and len(cached_features) == len(old_manifest):
        for old_idx, row in old_manifest.iterrows():
            reusable[(row["cache_key"], row["source_hash"])] = old_idx

    enriched_rows = []
    extracted_counts = {col: 0 for col in FEATURE_COLUMNS}
    computed = 0
    reused = 0

    for idx, record in df.iterrows():
        manifest_row = current_manifest.iloc[idx]
        reusable_idx = reusable.get((manifest_row["cache_key"], manifest_row["source_hash"]))
        if reusable_idx is not None:
            enriched_rows.append(cached_features.iloc[reusable_idx][FEATURE_COLUMNS].to_dict())
            reused += 1
            continue

        feature_row, counts = _build_feature_row(record, extractor)
        enriched_rows.append(feature_row)
        computed += 1
        for col, count in counts.items():
            extracted_counts[col] += count

    feature_df = _normalize_feature_df(pd.DataFrame(enriched_rows, columns=FEATURE_COLUMNS))
    os.makedirs(os.path.dirname(ENRICHED_FEATURES_PATH), exist_ok=True)
    feature_df.to_csv(ENRICHED_FEATURES_PATH, index=False)
    current_manifest.to_csv(ENRICHED_FEATURES_MANIFEST_PATH, index=False)

    counts = {col: int((~feature_df[col].map(is_missing_value)).sum()) for col in FEATURE_COLUMNS}
    LAST_CACHE_STATS["features"] = {
        "reused": reused,
        "computed": computed,
        "bootstrapped": False,
    }
    logger.info(f"Enriched features cache ready: reused={reused}, computed={computed}")
    return feature_df, counts


def ensure_embeddings(search_texts: list[str], embedder, cache_keys: list[str] | None = None) -> np.ndarray:
    """Return embedding cache, embedding only missing/changed rows."""
    cache_keys = cache_keys or [f"row:{i}" for i in range(len(search_texts))]
    current_manifest = pd.DataFrame({
        "cache_key": cache_keys,
        "source_hash": [
            hashlib.sha256(text.encode("utf-8")).hexdigest()
            for text in search_texts
        ],
        "cache_version": CACHE_VERSION,
        "embedding_model": EMBEDDING_MODEL_NAME,
    })

    old_manifest = _load_manifest(EMBEDDINGS_MANIFEST_PATH)
    cached_embeddings = None
    if os.path.exists(EMBEDDINGS_PATH):
        try:
            cached_embeddings = embedder.load_embeddings()
        except Exception as e:
            logger.warning(f"Failed to load embedding cache: {e}")

    if (
        cached_embeddings is not None
        and not _valid_manifest(old_manifest, ("embedding_model",))
        and len(cached_embeddings) == len(search_texts)
    ):
        logger.info("Bootstrapping embedding manifest from existing cache")
        current_manifest.to_csv(EMBEDDINGS_MANIFEST_PATH, index=False)
        LAST_CACHE_STATS["embeddings"] = {
            "reused": len(search_texts),
            "computed": 0,
            "bootstrapped": True,
        }
        return cached_embeddings

    reusable = {}
    if (
        cached_embeddings is not None
        and _valid_manifest(old_manifest, ("embedding_model",))
        and len(cached_embeddings) == len(old_manifest)
        and (old_manifest["embedding_model"] == EMBEDDING_MODEL_NAME).all()
    ):
        for old_idx, row in old_manifest.iterrows():
            reusable[(row["cache_key"], row["source_hash"])] = old_idx

    embedding_dim = embedder.embedding_dim
    embeddings = np.zeros((len(search_texts), embedding_dim), dtype=np.float32)
    new_indices = []
    new_texts = []
    reused = 0

    for idx, manifest_row in current_manifest.iterrows():
        reusable_idx = reusable.get((manifest_row["cache_key"], manifest_row["source_hash"]))
        if reusable_idx is not None:
            embeddings[idx] = cached_embeddings[reusable_idx]
            reused += 1
        else:
            new_indices.append(idx)
            new_texts.append(search_texts[idx])

    if new_texts:
        new_embeddings = embedder.embed_batch(new_texts)
        for idx, embedding in zip(new_indices, new_embeddings):
            embeddings[idx] = embedding

    embedder.save_embeddings(embeddings)
    current_manifest.to_csv(EMBEDDINGS_MANIFEST_PATH, index=False)
    LAST_CACHE_STATS["embeddings"] = {
        "reused": reused,
        "computed": len(new_texts),
        "bootstrapped": False,
    }
    logger.info(f"Embedding cache ready: reused={reused}, computed={len(new_texts)}")
    return embeddings
