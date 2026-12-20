"""FastAPI application for Enhanced Explosion Incident Similarity Engine."""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.api.routes import router, set_pipeline
from app.engine.pipeline import EnhancedPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load pipeline on startup."""
    logger.info("Starting Enhanced Similarity Engine...")
    pipeline = EnhancedPipeline()
    set_pipeline(pipeline)
    logger.info("Pipeline ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Enhanced Explosion Incident Similarity Engine",
    description="Combined Gower + Text Embedding similarity with NLP extraction",
    version="2.0.0",
    lifespan=lifespan,
)

app.include_router(router)

import os
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
async def root():
    return FileResponse(os.path.join(static_dir, "index.html"))
