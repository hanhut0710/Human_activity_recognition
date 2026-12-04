"""
app/ui/streamlit_app.py

Thin Streamlit entrypoint for the Real-Time Human Activity Recognition & Fall Detection Demo.
Uses lazy view switching so inactive views (Evaluation, Training) are never fetched or rendered
until selected.

Run with:
    streamlit run app/ui/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.ui.api_client import API_BASE_URL, fetch_catalog_summary
from app.ui.components.sidebar import render_sidebar
from app.ui.styles import inject_custom_css
from app.ui.views.evaluation_view import render_evaluation_view
from app.ui.views.live_demo_view import render_live_demo_view
from app.ui.views.training_view import render_training_view

st.set_page_config(
    page_title="HAR & Fall Detection — Real-Time Demo",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

st.markdown(
    """
    <div class="har-header">
        <h1>🛡️ Human Activity Recognition & Real-Time Fall Detection</h1>
        <p>Multi-Camera Skeleton Fusion (YOLO11-Pose / MediaPipe) + BiLSTM with Temporal Attention & Feature Engineering</p>
    </div>
    """,
    unsafe_allow_html=True,
)

catalog = fetch_catalog_summary()
if catalog is None:
    st.error(
        f"Cannot connect to FastAPI backend at `{API_BASE_URL}`.\n\n"
        "Please start the backend server first:\n"
        "`uvicorn app.main:app --host 0.0.0.0 --port 8000`"
    )
    st.stop()

render_sidebar(catalog)

VIEW_OPTIONS = {
    "live": "🎥 Live Demo & Fall Alert",
    "evaluation": "📊 Evaluation & Ablation Study",
    "training": "📈 Training & Hyperparameter Tuning",
}

selected_view = st.radio(
    "Navigation",
    options=list(VIEW_OPTIONS.keys()),
    format_func=lambda key: VIEW_OPTIONS[key],
    horizontal=True,
    label_visibility="collapsed",
)

st.divider()

if selected_view == "live":
    render_live_demo_view()
elif selected_view == "evaluation":
    render_evaluation_view()
elif selected_view == "training":
    render_training_view()
