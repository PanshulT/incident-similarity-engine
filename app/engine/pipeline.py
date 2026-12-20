"""
Enhanced Matching Pipeline — orchestrates extraction, text retrieval, and reranking.

Text-first approach:
  Stage 1: Retrieve candidates by embedding + BM25 text similarity.
  Stage 2: Rerank candidates with sparse-aware extracted field similarity.
  Final: α * structured_similarity + (1-α) * hybrid_text_similarity.
"""

import logging
import os
import re
import numpy as np
import pandas as pd

from app.config import (
    FEATURE_COLUMNS, CAT_FEATURES, NUM_FEATURES,
    DISPLAY_COLUMNS, EXTRACTION_CONFIDENCE_MIN,
    TEXT_CANDIDATE_MIN, TEXT_CANDIDATE_MULTIPLIER,
    HISTORICAL_CSV, EMBEDDINGS_PATH, ENRICHED_FEATURES_PATH,
    TUNING_CONFIG_PATH, HINDI_QUERY_EXPANSIONS,
    TEXT_ONLY_ALPHA, MANUAL_STRUCTURED_ALPHA, STRUCTURED_ONLY_ALPHA,
    load_tuning_config, load_weights,
)
from app.data.loader import load_historical_data
from app.engine.bm25 import BM25Index
from app.engine.cache_manager import ensure_embeddings, ensure_enriched_features, row_cache_key
from app.engine.canonicalizer import canonicalize_value
from app.engine.extractor import FieldExtractor
from app.engine.embedder import TextEmbedder
from app.engine.gower import compute_sparse_gower_distances, is_missing_value
from app.engine.postprocessor import post_process
from app.engine.query_logger import log_query
from app.engine.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


class EnhancedPipeline:
    """
    Combined text retrieval + sparse structured reranking pipeline.

    Designed for the real-world case: incident_details text is the primary data source
    and many historical structured fields are missing.
    """

    def __init__(self, extraction_strategy: str = "regex_fuzzy"):
        logger.info("Initializing EnhancedPipeline...")

        # Load and preprocess data
        self.df = load_historical_data()
        self.total_records = len(self.df)

        # Load weights
        self.weights = load_weights()
        self.tuning = load_tuning_config()
        self.weight_array = np.array(
            [self.weights.get(col, 1.0) for col in FEATURE_COLUMNS], dtype=np.float64
        )
        self.weight_source = "manual"

        # Initialize NLP extractor
        self.extractor = FieldExtractor(strategy=extraction_strategy)

        # Enrich historical rows from incident_details before structured scoring.
        self.feature_df = self._build_enriched_feature_df()
        self.numeric_ranges = {
            col: float(self.feature_df[col].max() - self.feature_df[col].min())
            if self.feature_df[col].notna().any() else 0.0
            for col in NUM_FEATURES
        }

        # Initialize lexical retrieval index.
        self.search_texts = self._build_search_texts()
        self.bm25 = BM25Index(self.search_texts)

        # Initialize embedder and load/compute corpus embeddings
        self.embedder = TextEmbedder()
        self.corpus_embeddings = self._init_embeddings()
        self.duplicate_groups = self._build_duplicate_groups()
        self.reranker = self._init_reranker()

        logger.info(
            f"Pipeline ready: {self.total_records} records, "
            f"weights={self.weight_source}, device={self.embedder.device}"
        )

    def _init_embeddings(self) -> np.ndarray:
        """Load or compute corpus embeddings."""
        cache_keys = [
            row_cache_key(record, idx)
            for idx, record in self.df.iterrows()
        ]
        return ensure_embeddings(self.search_texts, self.embedder, cache_keys=cache_keys)

    def _build_enriched_feature_df(self) -> pd.DataFrame:
        """Build model-ready historical features using incident_details enrichment."""
        feature_df, counts = ensure_enriched_features(self.df, self.extractor)
        self.enriched_field_counts = counts
        return feature_df

    SEARCH_TEXT_COLUMNS = [
        "title", "incident_details", "state", "district", "region",
        "explosive_device_type", "triggering_mechanism", "target",
        "terror_network", "place_of_incident",
    ]
    ENRICHED_SEARCH_COLUMNS = [
        "explosive_device_type", "triggering_mechanism", "target", "region", "state", "district",
    ]

    def _build_search_texts(self) -> list[str]:
        """Build one text document per record for BM25 and embedding retrieval.

        Concatenates the raw descriptive columns with the enriched (extracted)
        structured values, skipping missing/"Unknown" cells. Works column-wise
        instead of with DataFrame.iterrows(), which is far faster on large corpora,
        and produces byte-identical text so existing embedding caches stay valid.
        """
        def clean(series: pd.Series) -> list[str]:
            return ["" if is_missing_value(v) else str(v) for v in series.tolist()]

        columns = [clean(self.df[col]) for col in self.SEARCH_TEXT_COLUMNS if col in self.df.columns]
        columns += [
            clean(self.feature_df[col])
            for col in self.ENRICHED_SEARCH_COLUMNS if col in self.feature_df.columns
        ]
        if not columns:
            return [""] * len(self.df)
        return [" ".join(part for part in row if part) for row in zip(*columns)]

    def _init_reranker(self):
        """Initialize optional cross-encoder reranker only when configured."""
        reranker_cfg = self.tuning.get("reranker", {})
        if not reranker_cfg.get("enabled"):
            return None
        return CrossEncoderReranker(reranker_cfg.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"))

    def match(
        self,
        incident_text: str = None,
        structured_fields: dict = None,
        filters: dict = None,
        top_k: int = 5,
        alpha: float = 0.2,
    ) -> dict:
        """
        Find the top-K most similar historical incidents using combined similarity.

        Args:
            incident_text: Free-text incident description (primary input).
            structured_fields: Optional structured data from dropdowns.
            filters: Optional hard filters that restrict the searchable records.
            top_k: Number of results.
            alpha: Retained for API compatibility. The pipeline selects alpha automatically.

        Returns:
            Dict with matches, post_processing, and metadata.
        """
        if structured_fields is None:
            structured_fields = {}
        if filters is None:
            filters = {}
        incident_text = incident_text.strip() if incident_text and incident_text.strip() else None

        alpha, alpha_mode = self._resolve_alpha(incident_text, structured_fields)
        top_k = max(1, min(int(top_k), int(self.tuning["retrieval"].get("max_results", 100))))
        filter_mask = self._build_filter_mask(filters)
        filtered_count = int(filter_mask.sum())

        # ── Step 1: Query extraction ──
        extraction_report, enriched, query_confidences = self._extract_query_profile(
            incident_text, structured_fields
        )
        query_row = self._build_query_row(enriched)
        query_df = pd.DataFrame([query_row])[FEATURE_COLUMNS]

        # ── Step 2: Text-first retrieval scores ──
        text_weights = self._resolve_text_weights(incident_text)
        bm25_query = self._expand_bm25_query(incident_text)
        if incident_text and self.corpus_embeddings is not None:
            query_emb = self.embedder.embed_single(incident_text)
            text_similarities = self.embedder.compute_cosine_similarity(query_emb, self.corpus_embeddings)
            text_similarities = np.clip(text_similarities, 0, 1)
            bm25_similarities = self.bm25.score(bm25_query)
            hybrid_text_similarities = (
                text_weights["embedding"] * text_similarities
                + text_weights["bm25"] * bm25_similarities
            )
        else:
            text_similarities = np.zeros(self.total_records)
            bm25_similarities = np.zeros(self.total_records)
            hybrid_text_similarities = np.zeros(self.total_records)

        hybrid_text_similarities = np.where(filter_mask, hybrid_text_similarities, -1.0)

        if incident_text:
            candidate_pool_size = min(
                filtered_count,
                max(top_k * TEXT_CANDIDATE_MULTIPLIER, TEXT_CANDIDATE_MIN),
            )
            candidate_idx = np.argsort(hybrid_text_similarities)[::-1][:candidate_pool_size]
            candidate_idx = candidate_idx[filter_mask[candidate_idx]]
        else:
            candidate_pool_size = filtered_count
            candidate_idx = np.where(filter_mask)[0]

        # ── Step 3: Sparse-aware structured similarity for reranking ──
        gower_distances, structured_coverage = compute_sparse_gower_distances(
            query_df,
            self.feature_df,
            self.weight_array,
            query_confidences=query_confidences,
        )
        gower_similarities = (1.0 - gower_distances) * structured_coverage
        gower_similarities = np.where(filter_mask, gower_similarities, -1.0)

        # ── Step 4: Rerank candidate pool ──
        combined_scores = alpha * gower_similarities + (1 - alpha) * hybrid_text_similarities
        reranker_applied = False
        if self.reranker and incident_text and len(candidate_idx) > 0:
            reranker_cfg = self.tuning.get("reranker", {})
            rerank_n = min(int(reranker_cfg.get("top_n", 50)), len(candidate_idx))
            rerank_idx = candidate_idx[np.argsort(combined_scores[candidate_idx])[::-1][:rerank_n]]
            rerank_docs = [self.search_texts[int(idx)] for idx in rerank_idx]
            rerank_scores = self.reranker.score(incident_text, rerank_docs)
            combined_scores[rerank_idx] = (0.8 * combined_scores[rerank_idx]) + (0.2 * rerank_scores)
            reranker_applied = True

        k = min(top_k, len(candidate_idx))
        candidate_scores = combined_scores[candidate_idx]
        top_k_idx = candidate_idx[np.argsort(candidate_scores)[::-1][:k]]

        # ── Step 5: Build results ──
        matches = []
        query_series = query_df.iloc[0]

        for rank, idx in enumerate(top_k_idx, start=1):
            record = self.df.iloc[idx]

            incident_dict = {}
            for col in DISPLAY_COLUMNS:
                if col in record.index:
                    val = record[col]
                    if isinstance(val, (np.integer,)):
                        val = int(val)
                    elif isinstance(val, (np.floating,)):
                        val = float(val)
                    elif pd.isna(val):
                        val = None
                    else:
                        val = str(val)
                    incident_dict[col] = val

            contributions = self._compute_contributions(
                query_series,
                self.feature_df.iloc[idx],
                query_confidences,
            )
            explanation = self._build_match_explanation(
                contributions,
                bm25_query,
                int(idx),
                float(text_similarities[idx]),
                float(bm25_similarities[idx]),
                float(hybrid_text_similarities[idx]),
                text_weights,
                alpha,
                float(gower_similarities[idx]),
                float(combined_scores[idx]),
            )

            matches.append({
                "rank": rank,
                "combined_score": round(float(combined_scores[idx]) * 100, 2),
                "gower_similarity": round(float(gower_similarities[idx]) * 100, 2),
                "text_similarity": round(float(text_similarities[idx]) * 100, 2),
                "bm25_similarity": round(float(bm25_similarities[idx]) * 100, 2),
                "hybrid_text_similarity": round(float(hybrid_text_similarities[idx]) * 100, 2),
                "structured_coverage": round(float(structured_coverage[idx]) * 100, 2),
                "gower_distance": round(float(gower_distances[idx]), 4),
                "duplicate_group_size": self.duplicate_groups.get(int(idx), 1),
                "incident": incident_dict,
                "feature_contributions": contributions,
                "explanation": explanation,
            })

        # ── Step 6: Post-processing ──
        top_distances = (1.0 - combined_scores[top_k_idx]).tolist()
        pp = post_process(matches, top_distances)
        pp["extracted_fields"] = {
            field: {
                "value": info["value"],
                "confidence": info["confidence"],
                "source": info.get("source", ""),
            }
            for field, info in extraction_report.items()
        }
        pp["alpha_used"] = alpha
        pp["alpha_mode"] = alpha_mode
        pp["query_fields_used"] = query_row
        pp["retrieval"] = {
            "strategy": "embedding_bm25_then_sparse_rerank",
            "candidate_pool_size": int(candidate_pool_size),
            "bm25_weight": text_weights["bm25"],
            "embedding_weight": text_weights["embedding"],
            "bm25_query_expanded": bm25_query != (incident_text or ""),
            "filters_applied": self._clean_filters(filters),
            "filtered_records": filtered_count,
            "reranker_applied": reranker_applied,
        }
        if matches:
            pp["score_explanation"] = matches[0]["explanation"]

        response = {
            "matches": matches,
            "post_processing": pp,
            "metadata": {
                "total_records_searched": self.total_records,
                "filtered_records": filtered_count,
                "weight_source": self.weight_source,
                "alpha": alpha,
                "alpha_mode": alpha_mode,
                "extraction_strategy": self.extractor.strategy,
                "embedding_device": self.embedder.device,
                "retrieval_strategy": "embedding_bm25_then_sparse_rerank",
                "candidate_pool_size": int(candidate_pool_size),
                "enriched_field_counts": self.enriched_field_counts,
                "text_weights": text_weights,
                "cache_status": self.cache_status(),
                "duplicate_groups": self.duplicate_summary(),
                "tuning_config_path": TUNING_CONFIG_PATH,
                "reranker_enabled": bool(self.reranker),
            },
        }
        self._log_match_query(
            incident_text,
            structured_fields,
            filters,
            response,
            text_weights,
            alpha,
            alpha_mode,
        )
        return response

    def cache_status(self) -> dict:
        """Return cache and source-file status for API diagnostics."""
        from app.engine.cache_manager import LAST_CACHE_STATS

        def file_info(path: str) -> dict:
            exists = os.path.exists(path)
            return {
                "path": path,
                "exists": exists,
                "modified_at": os.path.getmtime(path) if exists else None,
            }

        return {
            "dataset": file_info(HISTORICAL_CSV),
            "enriched_features": {
                **file_info(ENRICHED_FEATURES_PATH),
                **LAST_CACHE_STATS.get("features", {}),
            },
            "embeddings": {
                **file_info(EMBEDDINGS_PATH),
                **LAST_CACHE_STATS.get("embeddings", {}),
                "shape": list(self.corpus_embeddings.shape) if self.corpus_embeddings is not None else None,
            },
        }

    def duplicate_summary(self) -> dict:
        """Return high-level duplicate/near-duplicate information."""
        group_sizes = list(self.duplicate_groups.values())
        duplicate_records = sum(1 for size in group_sizes if size > 1)
        if "incident_details" not in self.df.columns:
            duplicate_groups = 0
        else:
            normalized = (
                self.df["incident_details"]
                .fillna("")
                .astype(str)
                .str.lower()
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
            )
            duplicate_groups = int((normalized.value_counts() > 1).sum())
        return {
            "duplicate_records": duplicate_records,
            "duplicate_groups": duplicate_groups,
        }

    @staticmethod
    def _resolve_alpha(incident_text: str | None, structured_fields: dict) -> tuple[float, str]:
        """Select the scoring blend from the query input mode."""
        has_text = bool(incident_text and incident_text.strip())
        has_manual_structured_input = any(
            field in FEATURE_COLUMNS and not is_missing_value(value)
            for field, value in structured_fields.items()
        )

        if not has_text:
            return STRUCTURED_ONLY_ALPHA, "structured_only"
        if has_manual_structured_input:
            return MANUAL_STRUCTURED_ALPHA, "manual_structured_plus_text"
        return TEXT_ONLY_ALPHA, "text_only"

    def _resolve_text_weights(self, incident_text: str | None) -> dict:
        """Return embedding/BM25 weights, lowering BM25 for Devanagari queries."""
        text_cfg = self.tuning["text_weights"]
        embedding_weight = float(text_cfg.get("embedding", 0.75))
        bm25_weight = float(text_cfg.get("bm25", 0.25))

        if incident_text and DEVANAGARI_RE.search(incident_text):
            bm25_weight = float(text_cfg.get("bm25_for_devanagari_query", bm25_weight))
            embedding_weight = max(0.0, 1.0 - bm25_weight)

        total = embedding_weight + bm25_weight
        if total <= 0:
            return {"embedding": 1.0, "bm25": 0.0}
        return {
            "embedding": round(embedding_weight / total, 4),
            "bm25": round(bm25_weight / total, 4),
        }

    @staticmethod
    def _expand_bm25_query(incident_text: str | None) -> str:
        """Add controlled Hindi-English synonyms for lexical search."""
        if not incident_text:
            return ""
        additions = []
        for hindi, english in HINDI_QUERY_EXPANSIONS.items():
            if hindi in incident_text:
                additions.append(english)
        if not additions:
            return incident_text
        return " ".join([incident_text, *additions])

    def _build_filter_mask(self, filters: dict) -> np.ndarray:
        """Create a boolean mask for hard filters."""
        filters = self._clean_filters(filters)
        mask = np.ones(self.total_records, dtype=bool)
        if not filters:
            return mask

        for field in ["state", "district", "region", "incident_type", "explosive_device_type", "target"]:
            value = filters.get(field)
            if is_missing_value(value):
                continue
            if field in self.feature_df.columns:
                source = self.feature_df[field]
            elif field in self.df.columns:
                source = self.df[field]
            else:
                logger.warning("Ignoring filter on unknown field '%s'", field)
                continue
            mask &= (source.astype(str).str.lower().str.strip() == str(value).lower().strip()).to_numpy()

        if filters.get("date_from") or filters.get("date_to"):
            if "date" not in self.df.columns:
                logger.warning("Date filter requested but dataset has no 'date' column")
                return mask
            dates = pd.to_datetime(self.df["date"], errors="coerce")
            if filters.get("date_from"):
                mask &= (dates >= pd.to_datetime(filters["date_from"], errors="coerce")).to_numpy()
            if filters.get("date_to"):
                mask &= (dates <= pd.to_datetime(filters["date_to"], errors="coerce")).to_numpy()

        return mask

    @staticmethod
    def _clean_filters(filters: dict) -> dict:
        """Remove empty filter values."""
        return {
            key: value
            for key, value in (filters or {}).items()
            if not is_missing_value(value)
        }

    def _extract_query_profile(
        self,
        incident_text: str | None,
        structured_fields: dict,
    ) -> tuple[dict, dict, dict]:
        """Extract query fields and retain per-field confidence."""
        extraction_report = self.extractor.extract(incident_text) if incident_text else {}
        enriched = {}
        query_confidences = {}

        for field, value in structured_fields.items():
            if field in FEATURE_COLUMNS and not is_missing_value(value):
                enriched[field] = canonicalize_value(field, value)
                query_confidences[field] = 1.0

        for field, info in extraction_report.items():
            if field not in FEATURE_COLUMNS:
                continue
            if info.get("confidence", 0.0) < EXTRACTION_CONFIDENCE_MIN:
                continue
            if not is_missing_value(enriched.get(field)):
                continue
            enriched[field] = canonicalize_value(field, info["value"])
            query_confidences[field] = float(info["confidence"])

        return extraction_report, enriched, query_confidences

    def _build_query_row(self, enriched: dict) -> dict:
        """Prepare a single query row for sparse structured scoring."""
        query_row = {}
        for col in FEATURE_COLUMNS:
            val = enriched.get(col)
            if col in CAT_FEATURES:
                query_row[col] = "Unknown" if is_missing_value(val) else str(canonicalize_value(col, val)).strip()
            else:
                try:
                    query_row[col] = int(val) if not is_missing_value(val) else None
                except (ValueError, TypeError):
                    query_row[col] = None
        return query_row

    def _compute_contributions(
        self,
        query_row: pd.Series,
        match_row: pd.Series,
        query_confidences: dict,
    ) -> dict:
        """Per-feature similarity contribution for explainability."""
        contributions = {}
        active_weights = []
        for i, col in enumerate(FEATURE_COLUMNS):
            if not is_missing_value(query_row[col]):
                active_weights.append(float(self.weight_array[i]) * float(query_confidences.get(col, 1.0)))
        total_weight = sum(active_weights) or 1.0

        for i, col in enumerate(FEATURE_COLUMNS):
            q_val = query_row[col]
            m_val = match_row[col]
            weight = float(self.weight_array[i]) * float(query_confidences.get(col, 1.0))
            weight_pct = (weight / total_weight) * 100

            if is_missing_value(q_val) or is_missing_value(m_val):
                dist = 1.0
                is_match = False
                was_compared = False
            elif col in NUM_FEATURES:
                val_range = self.numeric_ranges.get(col, 0.0)
                dist = abs(float(q_val) - float(m_val)) / val_range if val_range > 0 else 0.0
                is_match = dist < 0.1
                was_compared = True
            else:
                dist = 0.0 if str(q_val).lower() == str(m_val).lower() else 1.0
                is_match = dist == 0.0
                was_compared = True

            contributions[col] = {
                "query_value": str(q_val),
                "match_value": str(m_val),
                "is_match": bool(is_match),
                "weight": round(float(weight), 2),
                "was_compared": bool(was_compared),
                "contribution_pct": round(float((1 - dist) * weight_pct), 2) if was_compared else 0.0,
            }

        return contributions

    def _build_match_explanation(
        self,
        contributions: dict,
        bm25_query: str,
        doc_idx: int,
        embedding_score: float,
        bm25_score: float,
        hybrid_text_score: float,
        text_weights: dict,
        alpha: float,
        gower_score: float,
        combined_score: float,
    ) -> dict:
        """Summarize why a result matched."""
        compared = [
            (field, data) for field, data in contributions.items()
            if data.get("was_compared")
        ]
        matched = [
            {"field": field, **data}
            for field, data in compared
            if data.get("is_match")
        ]
        mismatched = [
            {"field": field, **data}
            for field, data in compared
            if not data.get("is_match")
        ]
        ignored = [
            {"field": field, **data}
            for field, data in contributions.items()
            if not data.get("was_compared")
        ]

        matched.sort(key=lambda item: item.get("contribution_pct", 0), reverse=True)
        mismatched.sort(key=lambda item: item.get("weight", 0), reverse=True)

        text_component = (1 - alpha) * hybrid_text_score
        structured_component = alpha * gower_score
        dominant_signal = "structured" if structured_component > text_component else "text"

        return {
            "dominant_signal": dominant_signal,
            "score_breakdown": {
                "embedding": round(embedding_score * 100, 2),
                "bm25": round(bm25_score * 100, 2),
                "hybrid_text": round(hybrid_text_score * 100, 2),
                "gower": round(gower_score * 100, 2),
                "combined": round(combined_score * 100, 2),
                "alpha": alpha,
                "text_weight_embedding": text_weights["embedding"],
                "text_weight_bm25": text_weights["bm25"],
                "structured_component": round(structured_component * 100, 2),
                "text_component": round(text_component * 100, 2),
            },
            "matched_fields": matched[:8],
            "mismatched_fields": mismatched[:8],
            "ignored_fields": ignored[:8],
            "keyword_overlap": self.bm25.explain(bm25_query, doc_idx),
        }

    def _build_duplicate_groups(self) -> dict[int, int]:
        """Group exact duplicate incident descriptions after basic normalization."""
        if "incident_details" not in self.df.columns:
            return {}

        normalized = (
            self.df["incident_details"]
            .fillna("")
            .astype(str)
            .str.lower()
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )
        counts = normalized.value_counts()
        groups = {}
        for idx, text in normalized.items():
            if text:
                groups[int(idx)] = int(counts.get(text, 1))
        return groups

    @staticmethod
    def _log_match_query(
        incident_text: str | None,
        structured_fields: dict,
        filters: dict,
        response: dict,
        text_weights: dict,
        alpha: float,
        alpha_mode: str,
    ) -> None:
        """Persist non-sensitive query metadata for tuning and debugging."""
        matches = response.get("matches", [])
        top = matches[0] if matches else {}
        log_query({
            "query_text_chars": len(incident_text or ""),
            "manual_structured_fields": sorted(structured_fields.keys()),
            "filters": EnhancedPipeline._clean_filters(filters),
            "alpha": alpha,
            "alpha_mode": alpha_mode,
            "text_weights": text_weights,
            "top_k_returned": len(matches),
            "top_combined_score": top.get("combined_score"),
            "top_gower_similarity": top.get("gower_similarity"),
            "top_text_similarity": top.get("hybrid_text_similarity"),
            "candidate_pool_size": response.get("metadata", {}).get("candidate_pool_size"),
            "filtered_records": response.get("metadata", {}).get("filtered_records"),
        })
