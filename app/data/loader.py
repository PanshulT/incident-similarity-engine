"""Data loader — loads historical incident data from CSV."""

import logging
import pandas as pd

from app.config import HISTORICAL_CSV
from app.engine.preprocessor import preprocess

logger = logging.getLogger(__name__)


def load_historical_data(csv_path: str = None) -> pd.DataFrame:
    """Load and preprocess historical incidents CSV."""
    csv_path = csv_path or HISTORICAL_CSV
    logger.info(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, low_memory=False)
    logger.info(f"Raw records: {len(df)}")
    df = preprocess(df)
    return df
