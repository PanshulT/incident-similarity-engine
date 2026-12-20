"""Optional cross-encoder reranking hook."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Lazy wrapper around sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        logger.info("Loading reranker model '%s'...", model_name)
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def score(self, query: str, documents: list[str]) -> np.ndarray:
        """Return min-max normalized reranker scores in [0, 1]."""
        if not query or not documents:
            return np.zeros(len(documents), dtype=np.float64)
        raw = np.asarray(self.model.predict([(query, doc) for doc in documents]), dtype=np.float64)
        if raw.size == 0:
            return raw
        min_score = raw.min()
        max_score = raw.max()
        if max_score > min_score:
            return (raw - min_score) / (max_score - min_score)
        return np.ones_like(raw)
