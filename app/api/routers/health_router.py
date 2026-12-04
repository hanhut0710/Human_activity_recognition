"""
app/api/routers/health_router.py

Health check & runtime device / cached model status endpoint.
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends

from app.api.deps import get_model_registry
from app.engine.model_registry import ModelRegistry

router = APIRouter(prefix="/api/health", tags=["Health"])


@router.get("")
def health_check(registry: ModelRegistry = Depends(get_model_registry)) -> Dict[str, Any]:
    return {
        "status": "ok",
        "device": registry.device,
        "cached_models": registry.cached_models_summary(),
    }
