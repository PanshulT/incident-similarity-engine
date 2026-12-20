"""API routes for the Incident Similarity Engine."""

import logging
from fastapi import APIRouter, HTTPException

from app.schemas.incident import MatchRequest, ExtractRequest
from app.config import VALID_VALUES

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1")

# Pipeline will be injected at startup
pipeline = None


def set_pipeline(p):
    global pipeline
    pipeline = p


# Handlers are synchronous on purpose: matching is CPU-bound (embedding + scoring),
# and FastAPI runs plain `def` endpoints in a worker threadpool so one slow query
# does not block the event loop for every other request.


@router.get("/health")
def health():
    return {
        "status": "healthy",
        "engine": "incident_similarity",
        "records": pipeline.total_records if pipeline else 0,
        "device": pipeline.embedder.device if pipeline else "unknown",
    }


@router.get("/stats")
def stats():
    if not pipeline:
        raise HTTPException(503, "Pipeline not initialized")
    return {
        "total_records": pipeline.total_records,
        "weight_source": pipeline.weight_source,
        "embedding_device": pipeline.embedder.device,
        "embedding_dim": pipeline.embedder.embedding_dim,
        "extraction_strategy": pipeline.extractor.strategy,
        "weights": pipeline.weights,
        "tuning": pipeline.tuning,
        "cache_status": pipeline.cache_status(),
        "duplicate_summary": pipeline.duplicate_summary(),
    }


@router.get("/dropdown-options")
def dropdown_options():
    return VALID_VALUES


@router.post("/match")
def match_incidents(req: MatchRequest):
    if not pipeline:
        raise HTTPException(503, "Pipeline not initialized")

    if not req.incident_text and not req.get_structured_fields():
        raise HTTPException(400, "Provide incident_text and/or structured fields")

    try:
        result = pipeline.match(
            incident_text=req.incident_text,
            structured_fields=req.get_structured_fields(),
            filters=req.get_filters(),
            top_k=req.top_k,
            alpha=req.alpha,
        )
        return result
    except Exception:
        logger.exception("Match failed")
        raise HTTPException(500, "Matching failed; see server logs for details")


@router.post("/extract")
def extract_fields(req: ExtractRequest):
    """Preview field extraction from text without running similarity."""
    if not pipeline:
        raise HTTPException(503, "Pipeline not initialized")

    try:
        extracted = pipeline.extractor.extract(req.incident_text)
        return {
            "extracted_fields": {
                field: {"value": info["value"], "confidence": info["confidence"], "source": info.get("source", "")}
                for field, info in extracted.items()
            },
            "field_count": len(extracted),
        }
    except Exception:
        logger.exception("Extraction failed")
        raise HTTPException(500, "Extraction failed; see server logs for details")

