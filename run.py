"""Start the Enhanced Explosion Incident Similarity Engine server."""

import os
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
        host=os.getenv("ISE_HOST", "127.0.0.1"),
        port=int(os.getenv("ISE_PORT", "8001")),
        reload=os.getenv("ISE_RELOAD", "0") == "1",
        log_level="info",
    )
