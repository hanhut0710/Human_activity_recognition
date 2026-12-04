"""
app/main.py

FastAPI Application Entrypoint for Real-time Human Activity Recognition & Fall Detection.

Run from repository root:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.Config import DEMO_CONFIG
from app.api.deps import shutdown_services
from app.api.routers import (
    catalog_router,
    experiment_router,
    health_router,
    media_router,
    stream_router,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    shutdown_services()


app = FastAPI(
    title="Real-time HAR & Fall Detection API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount modular API routers
app.include_router(health_router)
app.include_router(catalog_router)
app.include_router(stream_router)
app.include_router(media_router)
app.include_router(experiment_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=int(DEMO_CONFIG["fastapi_port"]),
        reload=False,
    )
