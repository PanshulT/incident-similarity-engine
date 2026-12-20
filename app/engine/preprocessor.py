"""Data preprocessor — loads and cleans historical incident data."""

import logging
import pandas as pd

from app.config import (
    BAD_INCIDENT_DETAIL_VALUES,
    CAT_FEATURES,
    MIN_INCIDENT_DETAIL_CHARS,
    NUM_FEATURES,
)
from app.engine.canonicalizer import canonicalize_value

logger = logging.getLogger(__name__)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and prepare the DataFrame for similarity computation."""
    df = df.copy()

    null_strings = ["NULL", "None", "", "-", "null", "NA", "N/A", "nan"]
    df = df.replace(null_strings, pd.NA)

    if "incident_details" in df.columns:
        details = df["incident_details"].fillna("").astype(str).str.strip()
        bad_details = (
            details.str.len().lt(MIN_INCIDENT_DETAIL_CHARS)
            | details.str.lower().isin(BAD_INCIDENT_DETAIL_VALUES)
        )
        dropped = int(bad_details.sum())
        if dropped:
            logger.info(f"Dropping {dropped} rows with empty/test/too-short incident_details")
            df = df.loc[~bad_details].copy()

    for col in CAT_FEATURES:
        if col in df.columns:
            df[col] = (
                df[col]
                .map(lambda value: canonicalize_value(col, value))
                .fillna("Unknown")
                .astype(str)
                .str.strip()
            )

    for col in NUM_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round().astype("Int64")

    df = df.reset_index(drop=True)
    logger.info(f"Preprocessed {len(df)} records")
    return df
