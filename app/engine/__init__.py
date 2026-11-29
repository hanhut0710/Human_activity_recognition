"""
app.engine package containing the real-time HAR inference pipeline.
"""

from app.engine.har_engine import HAREngine, EngineConfig, COMBO_SPECS, get_available_catalog

__all__ = [
    "HAREngine",
    "EngineConfig",
    "COMBO_SPECS",
    "get_available_catalog",
]

