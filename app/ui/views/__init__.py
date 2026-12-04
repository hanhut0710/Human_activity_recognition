"""
app/ui/views/__init__.py
"""

from app.ui.views.evaluation_view import render_evaluation_view
from app.ui.views.live_demo_view import render_live_demo_view
from app.ui.views.training_view import render_training_view

__all__ = [
    "render_live_demo_view",
    "render_evaluation_view",
    "render_training_view",
]
