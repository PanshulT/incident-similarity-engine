"""BM25 lexical retrieval using rank-bm25."""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi


TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tokenize text for BM25 retrieval."""
    if not text:
        return []
    return TOKEN_RE.findall(str(text).lower())


class BM25Index:
    """Thin wrapper around rank-bm25 with normalized scores."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.doc_tokens = [tokenize(doc) for doc in documents]
        self.index = BM25Okapi(self.doc_tokens, k1=k1, b=b)

    def score(self, query: str) -> np.ndarray:
        """Return normalized BM25 scores in [0, 1]."""
        query_tokens = tokenize(query)
        if not query_tokens:
            return np.zeros(len(self.doc_tokens), dtype=np.float64)

        scores = np.asarray(self.index.get_scores(query_tokens), dtype=np.float64)
        max_score = scores.max() if len(scores) else 0.0
        if max_score > 0:
            scores = scores / max_score
        return scores

    def explain(self, query: str, doc_idx: int, max_terms: int = 8) -> dict:
        """Return lexical overlap details for one query/document pair."""
        query_tokens = tokenize(query)
        if not query_tokens or doc_idx < 0 or doc_idx >= len(self.doc_tokens):
            return {"overlap_terms": [], "overlap_count": 0, "query_token_count": len(set(query_tokens))}

        query_unique = list(dict.fromkeys(query_tokens))
        doc_terms = set(self.doc_tokens[doc_idx])
        overlap = [term for term in query_unique if term in doc_terms]
        return {
            "overlap_terms": overlap[:max_terms],
            "overlap_count": len(overlap),
            "query_token_count": len(query_unique),
        }
