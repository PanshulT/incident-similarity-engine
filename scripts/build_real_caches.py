"""Build enriched feature and embedding caches for the real incident corpus."""

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))


def build_caches(prefer_cpu: bool = True, verbose: bool = True):
    """Build or refresh caches, reusing unchanged rows incrementally."""
    if prefer_cpu:
        # Prefer predictable cache generation on shared GPU machines.
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        os.environ.setdefault("EMBEDDING_DEVICE", "cpu")

    from app.config import EMBEDDINGS_PATH, ENRICHED_FEATURES_PATH, HISTORICAL_CSV
    from app.engine.cache_manager import LAST_CACHE_STATS
    from app.engine.pipeline import EnhancedPipeline

    if verbose:
        print(f"Dataset: {HISTORICAL_CSV}")
    pipeline = EnhancedPipeline()
    if verbose:
        print(f"Records loaded: {pipeline.total_records}")
        print(f"Enriched features: {ENRICHED_FEATURES_PATH}")
        print(
            "Feature cache: "
            f"reused={LAST_CACHE_STATS['features']['reused']}, "
            f"computed={LAST_CACHE_STATS['features']['computed']}, "
            f"bootstrapped={LAST_CACHE_STATS['features']['bootstrapped']}"
        )
        print(f"Embeddings: {EMBEDDINGS_PATH}")
        print(f"Embedding shape: {pipeline.corpus_embeddings.shape}")
        print(f"Embedding device: {pipeline.embedder.device}")
        print(
            "Embedding cache: "
            f"reused={LAST_CACHE_STATS['embeddings']['reused']}, "
            f"computed={LAST_CACHE_STATS['embeddings']['computed']}, "
            f"bootstrapped={LAST_CACHE_STATS['embeddings']['bootstrapped']}"
        )

    return {
        "records": pipeline.total_records,
        "embedding_shape": pipeline.corpus_embeddings.shape,
        "feature_cache": LAST_CACHE_STATS["features"].copy(),
        "embedding_cache": LAST_CACHE_STATS["embeddings"].copy(),
    }


def main():
    build_caches()


if __name__ == "__main__":
    main()
