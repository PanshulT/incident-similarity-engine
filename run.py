"""Start the Enhanced Explosion Incident Similarity Engine server."""

import sys
from pathlib import Path

import uvicorn

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from scripts.build_real_caches import build_caches


if __name__ == "__main__":
    build_caches()
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info",
    )
