"""
app/api/routers/catalog_router.py

Endpoints for querying model combos, available .pt checkpoints,
and server-side filtered UP-Fall trial lists from RAM cache.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_catalog_service
from app.services.catalog_service import CatalogService

router = APIRouter(prefix="/api/catalog", tags=["Catalog"])


@router.get("/summary")
def get_catalog_summary(
    catalog_service: CatalogService = Depends(get_catalog_service),
) -> Dict[str, Any]:
    return catalog_service.get_summary()


@router.get("/trials")
def get_catalog_trials(
    model_type: Literal["yolo", "mediapipe"] = Query(default="yolo"),
    split: Optional[str] = Query(default="test"),
    class_name: Optional[str] = Query(default=None),
    catalog_service: CatalogService = Depends(get_catalog_service),
) -> Dict[str, Any]:
    trials = catalog_service.get_trials(
        model_type=model_type,
        split=split,
        class_name=class_name,
    )
    return {
        "model_type": model_type,
        "split": split,
        "class_name": class_name,
        "count": len(trials),
        "trials": trials,
    }
