"""Shared fixtures.

Tests run against the bundled synthetic dataset, with caches written to a temp
directory, and use a small deterministic hashing embedder instead of downloading
the sentence-transformer model, so the suite is fast and runs offline.
"""

import os
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Must be set before `app.config` is imported anywhere.
_TMP = tempfile.mkdtemp(prefix="ise-tests-")
os.environ["ISE_DATA_CSV"] = str(ROOT / "data" / "sample_incidents.csv")
os.environ["ISE_CACHE_DIR"] = os.path.join(_TMP, "models")
os.environ["ISE_LOG_DIR"] = os.path.join(_TMP, "logs")


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder with the TextEmbedder interface."""

    embedding_dim = 64
    device = "cpu"

    def __init__(self, *args, **kwargs):
        pass

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.embedding_dim, dtype=np.float32)
        for token in str(text).lower().split():
            v[zlib.crc32(token.encode("utf-8")) % self.embedding_dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_single(self, text):
        return self._vec(text)

    def embed_batch(self, texts, batch_size=128, show_progress=False):
        return np.stack([self._vec(t) for t in texts]).astype(np.float32)

    def compute_cosine_similarity(self, query, corpus):
        return corpus @ query.reshape(-1)

    def save_embeddings(self, embeddings, path=None):
        from app.config import EMBEDDINGS_PATH
        path = path or EMBEDDINGS_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, embeddings)

    def load_embeddings(self, path=None):
        from app.config import EMBEDDINGS_PATH
        return np.load(path or EMBEDDINGS_PATH)


@pytest.fixture(scope="session")
def pipeline():
    import app.engine.pipeline as pipeline_module
    pipeline_module.TextEmbedder = FakeEmbedder
    return pipeline_module.EnhancedPipeline()
