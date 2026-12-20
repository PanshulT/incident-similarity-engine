"""Append-only query metadata logging for debugging and tuning."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone

from app.config import QUERY_LOG_PATH

logger = logging.getLogger(__name__)


def log_query(payload: dict) -> None:
    """Write one query summary as JSONL without blocking the response path."""
    try:
        os.makedirs(os.path.dirname(QUERY_LOG_PATH), exist_ok=True)
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        with open(QUERY_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except Exception as exc:
        logger.warning("Failed to write query log: %s", exc)
