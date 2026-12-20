"""
Text embedding engine using sentence-transformers.
Generates dense vector representations for semantic similarity search.
"""

import os
import logging
import numpy as np
import pandas as pd

from app.config import EMBEDDING_MODEL_NAME, EMBEDDINGS_PATH

logger = logging.getLogger(__name__)


class TextEmbedder:
    """Generates and manages sentence embeddings for incident texts."""

    def __init__(self, model_name: str = None):
        # Heavy imports are deferred so the rest of the package (and its tests)
        # can be used without torch installed.
        import torch
        from sentence_transformers import SentenceTransformer

        model_name = model_name or EMBEDDING_MODEL_NAME
        requested_device = os.getenv("EMBEDDING_DEVICE")
        device = requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading embedding model '{model_name}' on {device}...")

        try:
            self.model = SentenceTransformer(model_name, device=device)
        except Exception as e:
            if device == "cpu":
                raise
            logger.warning(f"Failed to load embedding model on {device}: {e}. Falling back to CPU.")
            device = "cpu"
            self.model = SentenceTransformer(model_name, device=device)
        self.device = device
        self.embedding_dim = self.model.get_embedding_dimension()
        logger.info(f"Embedding model ready: dim={self.embedding_dim}, device={device}")

    def embed_single(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        if not text or not text.strip():
            return np.zeros(self.embedding_dim, dtype=np.float32)
        return self.model.encode(
            text, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False,
        ).astype(np.float32)

    def embed_batch(self, texts: list[str], batch_size: int = 128, show_progress: bool = True) -> np.ndarray:
        """Generate embeddings for a batch of texts."""
        clean = [t if (t and isinstance(t, str) and t.strip()) else "No details available" for t in texts]
        logger.info(f"Embedding {len(clean)} texts (batch_size={batch_size})...")
        embeddings = self.model.encode(
            clean, convert_to_numpy=True, normalize_embeddings=True,
            batch_size=batch_size, show_progress_bar=show_progress,
        )
        logger.info(f"Embeddings generated: shape={embeddings.shape}")
        return embeddings.astype(np.float32)

    def compute_cosine_similarity(self, query: np.ndarray, corpus: np.ndarray) -> np.ndarray:
        """Cosine similarity (embeddings are L2-normalized, so dot product = cosine)."""
        if query.ndim == 1:
            query = query.reshape(1, -1)
        return np.dot(corpus, query.T).flatten()

    def save_embeddings(self, embeddings: np.ndarray, path: str = None):
        path = path or EMBEDDINGS_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, embeddings)
        logger.info(f"Embeddings saved: {path} ({embeddings.shape})")

    def load_embeddings(self, path: str = None) -> np.ndarray:
        path = path or EMBEDDINGS_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"Embeddings not found: {path}")
        embeddings = np.load(path)
        logger.info(f"Embeddings loaded: {path} ({embeddings.shape})")
        return embeddings

    def embed_dataframe(self, df: pd.DataFrame, text_column: str = "incident_details", save: bool = True) -> np.ndarray:
        """Embed all texts from a DataFrame column."""
        texts = df[text_column].fillna("").tolist()
        embeddings = self.embed_batch(texts)
        if save:
            self.save_embeddings(embeddings)
        return embeddings
