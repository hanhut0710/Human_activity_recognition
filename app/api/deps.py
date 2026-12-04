"""
app/api/deps.py

Centralized singleton dependency providers for FastAPI routers.
"""

from __future__ import annotations

from app.engine.model_registry import ModelRegistry
from app.engine.stream_engine import StreamEngine
from app.services.catalog_service import CatalogService
from app.services.experiment_service import ExperimentService

_experiment_service = ExperimentService()
_catalog_service = CatalogService(experiment_service=_experiment_service)
_model_registry = ModelRegistry()
_stream_engine = StreamEngine(
    registry=_model_registry,
    catalog_service=_catalog_service,
    experiment_service=_experiment_service,
)


def get_experiment_service() -> ExperimentService:
    return _experiment_service


def get_catalog_service() -> CatalogService:
    return _catalog_service


def get_model_registry() -> ModelRegistry:
    return _model_registry


def get_stream_engine() -> StreamEngine:
    return _stream_engine


def shutdown_services() -> None:
    """Cleanly stop active video threads and release cached pose models on exit."""
    _stream_engine.stop()
    _model_registry.close_all()
