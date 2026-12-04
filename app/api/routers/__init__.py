"""
app/api/routers/__init__.py
"""

from app.api.routers.catalog_router import router as catalog_router
from app.api.routers.experiment_router import router as experiment_router
from app.api.routers.health_router import router as health_router
from app.api.routers.media_router import router as media_router
from app.api.routers.stream_router import router as stream_router

__all__ = [
    "catalog_router",
    "experiment_router",
    "health_router",
    "media_router",
    "stream_router",
]
