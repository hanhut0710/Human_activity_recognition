"""
app/ui/streamlit_app.py

Streamlit Web Dashboard for Real-time Human Activity Recognition & Fall Detection.
- Tab 1 (Real-time Demo): Embeds the FastAPI MJPEG stream directly via
  <img src="http://localhost:8000/api/video_feed"> outside @st.fragment so video
  playback remains smooth (>= 20 FPS), and polls /api/telemetry every 0.25s.
- Tab 2 (Evaluation & Ablation): Displays 4-combo Test metrics, Per-Class F1,
  interactive 7x7 Confusion Matrices, Temporal Attention alignment, and Ablation report.
- Tab 3 (Training & Tuning): Displays 6-config hyperparameter tuning ranking and
  interactive multi-combo Learning Curves from Tuan's training pipeline.
"""

from __future__ import annotations

import html
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.Config import CLASSES, DEMO_CONFIG


API_BASE_URL = os.environ.get(
    "HAR_API_URL", f"http://localhost:{DEMO_CONFIG['fastapi_port']}"
).rstrip("/")


# ==================== PAGE CONFIG & CUSTOM CSS ====================

st.set_page_config(
    page_title="HAR & Fall Detection Real-time Demo",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @keyframes pulse-red {
        0%   { background-color: #b91c1c; box-shadow: 0 0 8px rgba(239, 68, 68, 0.7); }
        50%  { background-color: #ef4444; box-shadow: 0 0 24px rgba(239, 68, 68, 1.0); }
        100% { background-color: #b91c1c; box-shadow: 0 0 8px rgba(239, 68, 68, 0.7); }
    }
    .fall-alert-banner {
        animation: pulse-red 0.75s infinite;
        color: #ffffff;
        padding: 14px 18px;
        border-radius: 10px;
        border: 2px solid #fecaca;
        font-size: 1.15rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 10px;
        letter-spacing: 0.4px;
    }
    .safe-status-banner {
        background-color: #0f291e;
        color: #86efac;
        padding: 12px 18px;
        border-radius: 10px;
        border: 1px solid #166534;
        font-size: 1.0rem;
        font-weight: 600;
        text-align: center;
        margin-bottom: 10px;
    }
    .idle-status-banner {
        background-color: #1e293b;
        color: #cbd5e1;
        padding: 12px 18px;
        border-radius: 10px;
        border: 1px solid #334155;
        font-size: 1.0rem;
        font-weight: 600;
        text-align: center;
        margin-bottom: 10px;
    }
    .video-frame-wrapper {
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #334155;
        background-color: #0f172a;
    }
    .benchmark-card {
        background-color: #0f172a;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 10px 12px;
        font-size: 0.85rem;
        line-height: 1.5;
        margin-bottom: 8px;
    }
    .har-table-wrap {
        width: 100%;
        overflow-x: auto;
        overflow-y: auto;
        border: 1px solid #334155;
        border-radius: 8px;
        background-color: #0f172a;
        margin-bottom: 12px;
    }
    .har-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.84rem;
        color: #e2e8f0;
    }
    .har-table th {
        position: sticky;
        top: 0;
        background-color: #1e293b;
        color: #f8fafc;
        text-align: left;
        padding: 8px 10px;
        border-bottom: 1px solid #334155;
        white-space: nowrap;
    }
    .har-table td {
        padding: 7px 10px;
        border-bottom: 1px solid rgba(51, 65, 85, 0.55);
        white-space: nowrap;
    }
    .har-table tr:nth-child(even) td {
        background-color: rgba(30, 41, 59, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================== API CLIENT & TABLE HELPERS ====================

@st.cache_resource
def _can_use_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        return False


def render_table(df: pd.DataFrame, height: Optional[int] = None) -> None:
    """Render DataFrame cleanly even when pyarrow conflicts with NumPy 1.26.x."""
    if _can_use_pyarrow():
        kwargs: Dict[str, Any] = {"use_container_width": True, "hide_index": True}
        if height is not None:
            kwargs["height"] = height
        st.dataframe(df, **kwargs)
        return

    headers_html = "".join(f"<th>{html.escape(str(col))}</th>" for col in df.columns)
    rows_html: List[str] = []
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            val = row[col]
            if isinstance(val, float) and not pd.isna(val):
                cell_str = f"{val:.4g}" if abs(val) < 1e-2 else f"{val:.4f}".rstrip("0").rstrip(".")
            elif pd.isna(val):
                cell_str = ""
            else:
                cell_str = str(val)
            cells.append(f"<td>{html.escape(cell_str)}</td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    max_h_style = f"max-height: {int(height)}px;" if height is not None else ""
    table_html = (
        f'<div class="har-table-wrap" style="{max_h_style}">'
        f'<table class="har-table"><thead><tr>{headers_html}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>'
    )
    st.markdown(table_html, unsafe_allow_html=True)

@st.cache_data(ttl=5.0)
def fetch_catalog(api_url: str) -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(f"{api_url}/api/catalog", timeout=2.0)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


@st.cache_data(ttl=30.0)
def fetch_evaluation(api_url: str) -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(f"{api_url}/api/experiments/evaluation", timeout=3.0)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


@st.cache_data(ttl=30.0)
def fetch_training(api_url: str) -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(f"{api_url}/api/experiments/training", timeout=3.0)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


@st.cache_data(ttl=30.0)
def fetch_tuning(api_url: str) -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(f"{api_url}/api/experiments/tuning", timeout=3.0)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


@st.cache_data(ttl=60.0)
def fetch_figure_bytes(api_url: str, figure_name: str) -> Optional[bytes]:
    try:
        resp = requests.get(f"{api_url}/api/experiments/figure/{figure_name}", timeout=5.0)
        if resp.status_code == 200:
            return resp.content
    except requests.RequestException:
        return None
    return None


def fetch_telemetry(api_url: str) -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(f"{api_url}/api/telemetry", timeout=1.0)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def post_api(api_url: str, path: str, payload: Optional[Dict[str, Any]] = None) -> tuple[bool, Any]:
    try:
        resp = requests.post(f"{api_url}{path}", json=payload, timeout=5.0)
        if resp.status_code == 200:
            return True, resp.json()
        return False, resp.text
    except requests.RequestException as exc:
        return False, str(exc)


# ==================== PLOTLY CHART BUILDERS ====================

COMBO_COLORS: Dict[str, str] = {
    "yolo_fe": "#22c55e",
    "yolo_no_fe": "#38bdf8",
    "mediapipe_fe": "#f59e0b",
    "mediapipe_no_fe": "#f43f5e",
}

COMBO_LABELS: Dict[str, str] = {
    "yolo_fe": "YOLO (With FE)",
    "yolo_no_fe": "YOLO (No FE)",
    "mediapipe_fe": "MediaPipe (With FE)",
    "mediapipe_no_fe": "MediaPipe (No FE)",
}


def build_probability_chart(probs: Dict[str, float], fall_threshold: float) -> go.Figure:
    """Create Horizontal Bar Chart for the 7 HAR action probabilities."""
    ordered_classes = list(reversed(CLASSES))
    values = [float(probs.get(cls_name, 0.0)) * 100.0 for cls_name in ordered_classes]
    colors = [
        "#ef4444" if cls_name == "fall" else ("#38bdf8" if val >= 30.0 else "#64748b")
        for cls_name, val in zip(ordered_classes, values)
    ]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=[c.replace("_", " ").title() for c in ordered_classes],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_vline(
        x=fall_threshold * 100.0,
        line_dash="dash",
        line_color="#f87171",
        annotation_text=f"Fall Thresh ({fall_threshold * 100:.0f}%)",
        annotation_position="top right",
    )
    fig.update_layout(
        height=310,
        margin=dict(l=10, r=42, t=28, b=12),
        xaxis=dict(range=[0, 105], title="Probability (%)", gridcolor="rgba(148, 163, 184, 0.15)"),
        yaxis=dict(title=""),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#e2e8f0", size=12),
    )
    return fig


def build_attention_chart(attn_weights: List[float]) -> go.Figure:
    """Create compact line/area chart of BiLSTM Temporal Attention weights over 36 frames."""
    x_vals = list(range(len(attn_weights)))
    fig = go.Figure(
        go.Scatter(
            x=x_vals,
            y=attn_weights,
            mode="lines",
            fill="tozeroy",
            line=dict(color="#a78bfa", width=2),
            fillcolor="rgba(167, 139, 250, 0.25)",
        )
    )
    fig.update_layout(
        height=150,
        margin=dict(l=10, r=14, t=22, b=18),
        title=dict(text="Temporal Attention Weights (36-frame Window)", font=dict(size=12)),
        xaxis=dict(title="Frame in Window", gridcolor="rgba(148, 163, 184, 0.12)"),
        yaxis=dict(title="Weight", gridcolor="rgba(148, 163, 184, 0.12)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#e2e8f0", size=11),
    )
    return fig


def build_combo_comparison_chart(metrics_rows: List[Dict[str, Any]]) -> go.Figure:
    """Create grouped bar chart comparing 4 combos across key Test metrics."""
    metric_specs = [
        ("overall_accuracy_pct", "Overall Acc"),
        ("macro_f1_pct", "Macro F1"),
        ("fall_precision_pct", "Fall Precision"),
        ("fall_recall_pct", "Fall Recall"),
        ("fall_f1_pct", "Fall F1"),
    ]
    x_labels = [label for _, label in metric_specs]
    fig = go.Figure()
    for row in metrics_rows:
        cid = str(row.get("combo_name", ""))
        name = str(row.get("display_name", cid))
        vals = [float(row.get(k) or 0.0) for k, _ in metric_specs]
        fig.add_trace(
            go.Bar(
                name=name,
                x=x_labels,
                y=vals,
                marker_color=COMBO_COLORS.get(cid, "#64748b"),
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
            )
        )
    fig.update_layout(
        barmode="group",
        height=390,
        margin=dict(l=12, r=12, t=34, b=16),
        yaxis=dict(range=[0, 108], title="Score (%)", gridcolor="rgba(148, 163, 184, 0.15)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#e2e8f0", size=12),
    )
    return fig


def build_per_class_f1_chart(per_class_rows: List[Dict[str, Any]]) -> go.Figure:
    """Create grouped bar chart comparing per-class F1 (%) across all 4 combos."""
    df = pd.DataFrame(per_class_rows)
    fig = go.Figure()
    for cid in ("yolo_fe", "yolo_no_fe", "mediapipe_fe", "mediapipe_no_fe"):
        sub = df[df["combo_name"] == cid]
        if sub.empty:
            continue
        f1_by_cls = {str(r["class_name"]): float(r["f1"]) * 100.0 for _, r in sub.iterrows()}
        y_vals = [f1_by_cls.get(c, 0.0) for c in CLASSES]
        fig.add_trace(
            go.Bar(
                name=COMBO_LABELS.get(cid, cid),
                x=[c.replace("_", " ").title() for c in CLASSES],
                y=y_vals,
                marker_color=COMBO_COLORS.get(cid, "#64748b"),
                text=[f"{v:.1f}" for v in y_vals],
                textposition="outside",
            )
        )
    fig.update_layout(
        barmode="group",
        height=380,
        margin=dict(l=12, r=12, t=34, b=16),
        yaxis=dict(range=[0, 112], title="F1-Score (%)", gridcolor="rgba(148, 163, 184, 0.15)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#e2e8f0", size=12),
    )
    return fig


def build_confusion_matrix_chart(matrix: List[List[float]], normalized: bool) -> go.Figure:
    """Create interactive 7x7 Plotly heatmap for confusion matrix."""
    cls_labels = [c.replace("_", " ").title() for c in CLASSES]
    z_vals = [[v * 100.0 for v in row] for row in matrix] if normalized else matrix
    text_vals = (
        [[f"{v:.1f}%" for v in row] for row in z_vals]
        if normalized
        else [[f"{int(v)}" for v in row] for row in z_vals]
    )
    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=cls_labels,
            y=cls_labels,
            text=text_vals,
            texttemplate="%{text}",
            colorscale="Blues",
            hoverongaps=False,
            zmin=0,
            zmax=100 if normalized else None,
        )
    )
    fig.update_layout(
        height=430,
        margin=dict(l=16, r=16, t=24, b=24),
        xaxis=dict(title="Predicted Class"),
        yaxis=dict(title="True Class", autorange="reversed"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#e2e8f0", size=12),
    )
    return fig


def build_tuning_ranking_chart(ranking_rows: List[Dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart comparing Mean Val Macro F1 across 6 tuning configurations."""
    ordered = list(reversed(ranking_rows))
    y_labels = [
        f"{r['config_id']} (lr={r['lr']}, wd={r['weight_decay']}, cw={r['class_weights']})"
        for r in ordered
    ]
    x_vals = [float(r["mean_val_macro_f1"]) * 100.0 for r in ordered]
    colors = ["#22c55e" if r["config_id"] == "cfg3_lr_3e3" else "#38bdf8" for r in ordered]
    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=y_labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.2f}%" for v in x_vals],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        height=310,
        margin=dict(l=12, r=50, t=24, b=16),
        xaxis=dict(range=[60, 78], title="Mean Validation Macro F1 (%)", gridcolor="rgba(148, 163, 184, 0.15)"),
        yaxis=dict(title=""),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#e2e8f0", size=12),
    )
    return fig


def build_learning_curves_chart(
    combos_data: Dict[str, Any],
    selected_combos: List[str],
    metric_key: str,
    metric_label: str,
) -> go.Figure:
    """Interactive multi-combo line chart across epochs."""
    fig = go.Figure()
    is_pct = metric_key in {"train_macro_f1", "val_macro_f1", "train_accuracy", "val_accuracy"}
    for cid in selected_combos:
        hist = combos_data.get(cid, {}).get("history", [])
        if not hist:
            continue
        epochs = [int(r["epoch"]) for r in hist]
        vals = [float(r[metric_key]) * (100.0 if is_pct else 1.0) for r in hist]
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=vals,
                mode="lines+markers",
                name=COMBO_LABELS.get(cid, cid),
                line=dict(color=COMBO_COLORS.get(cid, "#94a3b8"), width=2.5),
                marker=dict(size=5),
            )
        )
    fig.update_layout(
        height=380,
        margin=dict(l=14, r=14, t=30, b=16),
        xaxis=dict(title="Epoch", gridcolor="rgba(148, 163, 184, 0.15)"),
        yaxis=dict(
            title=f"{metric_label} (%)" if is_pct else metric_label,
            gridcolor="rgba(148, 163, 184, 0.15)",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#e2e8f0", size=12),
    )
    return fig


# ==================== HEADER & CATALOG ====================

st.title("🚨 Real-time Human Activity Recognition & Fall Detection")
st.caption(
    "FastAPI MJPEG Stream + BiLSTM Temporal Attention | Tích hợp 4 Mô hình Đã Huấn luyện & Kết quả Thực nghiệm (YOLO / MediaPipe × FE / No-FE)"
)

catalog = fetch_catalog(API_BASE_URL)
if catalog is None:
    st.error(
        f"Cannot connect to FastAPI Backend at `{API_BASE_URL}`. "
        "Please start the backend server first:\n\n"
        "```bash\n"
        "uvicorn app.api:app --host 0.0.0.0 --port 8000\n"
        "```"
    )
    st.stop()


# ==================== SIDEBAR CONTROLS ====================

with st.sidebar:
    st.header("1. Model & Feature Engineering")
    combos = catalog.get("combos", [])
    combo_labels = {
        c["combo_id"]: (f"★ {c['label']}" if c.get("recommended") else c["label"])
        for c in combos
    }
    combo_ids = [c["combo_id"] for c in combos]
    rec_id = catalog.get("recommended_combo_id", "yolo_fe")
    default_combo_idx = combo_ids.index(rec_id) if rec_id in combo_ids else 0

    selected_combo_id = st.selectbox(
        "Model Combination (4 Combos)",
        options=combo_ids,
        format_func=lambda cid: combo_labels.get(cid, cid),
        index=default_combo_idx,
    )
    selected_combo = next((c for c in combos if c["combo_id"] == selected_combo_id), combos[0])
    model_type = selected_combo["model_type"]
    use_fe = selected_combo["use_fe"]

    bench = selected_combo.get("benchmark") or {}
    if bench:
        st.markdown(
            f"""
            <div class="benchmark-card">
                <b>Benchmark (Test Subjects 16–17):</b><br/>
                • Overall Acc: <b>{bench.get('overall_accuracy_pct', 0.0):.2f}%</b> &nbsp;|&nbsp;
                  Macro F1: <b>{bench.get('macro_f1_pct', 0.0):.2f}%</b><br/>
                • Fall F1: <b>{bench.get('fall_f1_pct', 0.0):.2f}%</b> &nbsp;|&nbsp;
                  Val F1: <b>{bench.get('val_macro_f1_pct', 0.0):.2f}%</b><br/>
                • Best Epoch: <b>{bench.get('best_epoch', '-')}</b> &nbsp;|&nbsp;
                  Params: <b>{int(bench.get('num_params', 0)):,}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

    available_ckpts = catalog.get("checkpoints", [])
    matching_ckpts = [
        c
        for c in available_ckpts
        if c.get("combo_id") == selected_combo_id and not c.get("is_alias", False)
    ]
    ckpt_options = ["Auto-select (Official Best)"] + [c["filename"] for c in matching_ckpts]
    chosen_ckpt = st.selectbox("Checkpoint (.pt)", options=ckpt_options, index=0)
    checkpoint_name = None if chosen_ckpt == "Auto-select (Official Best)" else chosen_ckpt

    if not selected_combo.get("checkpoint_exists") and checkpoint_name is None:
        st.warning(
            "No trained `.pt` found in `models/BiLSTM/checkpoint_biLSTM/` for this combo yet. "
            "Demo runs with initialized BiLSTM weights until checkpoints are added."
        )

    st.divider()
    st.header("2. Video Source")
    source_type = st.radio(
        "Source Type",
        options=["upfall_trial", "webcam", "file"],
        format_func=lambda s: {
            "upfall_trial": "UP-Fall Trial (Test / Valid / Train)",
            "webcam": "Live Webcam",
            "file": "Video File (.mp4 / .avi)",
        }[s],
        index=0,
    )

    trial_key: Optional[str] = None
    split_sel = "test"
    webcam_id = 0
    video_path: Optional[str] = None
    yolo_weights = "yolo11m-pose.pt"
    mp_variant = "full"
    rot_tta = False

    if source_type == "upfall_trial":
        trials = catalog.get("trials", {}).get(model_type, [])
        split_sel = st.selectbox("Dataset Split", options=["test", "valid", "train"], index=0)
        split_trials = [t for t in trials if t["split"] == split_sel]

        filter_cls = st.selectbox(
            "Filter Activity Class",
            options=["all"] + CLASSES,
            index=1 if "fall" in CLASSES else 0,
        )
        if filter_cls != "all":
            filtered_trials = [t for t in split_trials if t["class_name"] == filter_cls]
        else:
            filtered_trials = split_trials

        if filtered_trials:
            trial_keys = [t["trial_key"] for t in filtered_trials]
            featured_key = catalog.get("featured_trial_key", "sub17_act01_trial02")
            default_trial_idx = trial_keys.index(featured_key) if featured_key in trial_keys else 0
            trial_map = {
                t["trial_key"]: (
                    f"★ {t['trial_key']} — {t['activity_name']} ({t['n_frames']} frames)"
                    if t["trial_key"] == featured_key
                    else f"{t['trial_key']} — {t['activity_name']} ({t['n_frames']} frames)"
                )
                for t in filtered_trials
            }
            trial_key = st.selectbox(
                "Select Trial",
                options=trial_keys,
                index=default_trial_idx,
                format_func=lambda k: trial_map[k],
            )
        else:
            st.warning("No matching trials found in keypoints metadata.")

    elif source_type == "webcam":
        webcam_id = int(st.number_input("Webcam Device ID", min_value=0, max_value=10, value=0, step=1))
    else:
        uploaded_file = st.file_uploader("Upload Video File", type=["mp4", "avi", "mov", "mkv"])
        if uploaded_file is not None:
            if st.session_state.get("last_uploaded_name") != uploaded_file.name:
                try:
                    up_resp = requests.post(
                        f"{API_BASE_URL}/api/upload_video",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                        timeout=15.0,
                    )
                    if up_resp.status_code == 200:
                        st.session_state["uploaded_video_path"] = up_resp.json()["video_path"]
                        st.session_state["last_uploaded_name"] = uploaded_file.name
                except requests.RequestException as exc:
                    st.error(f"Upload failed: {exc}")
        default_vpath = st.session_state.get("uploaded_video_path", "")
        video_path = st.text_input("Or Local Video Path", value=default_vpath)

    if source_type in ("webcam", "file"):
        if model_type == "yolo":
            yolo_weights = st.selectbox(
                "YOLO Pose Weights",
                options=["yolo11m-pose.pt", "yolo11s-pose.pt", "yolo11n-pose.pt"],
                index=0,
            )
        else:
            mp_variant = st.selectbox("MediaPipe Model", options=["full", "lite", "heavy"], index=0)
        rot_tta = st.checkbox("Enable Rotation TTA Fallback (slower)", value=False)

    st.divider()
    st.header("3. Real-time Thresholds")
    fall_threshold = st.slider(
        "Fall Alert Threshold",
        min_value=0.10,
        max_value=0.95,
        value=float(DEMO_CONFIG["fall_threshold"]),
        step=0.05,
    )
    infer_stride = st.slider(
        "Inference Stride (frames)",
        min_value=1,
        max_value=9,
        value=int(DEMO_CONFIG["infer_stride"]),
        step=1,
    )
    ema_alpha = st.slider(
        "EMA Smoothing Alpha",
        min_value=0.10,
        max_value=1.00,
        value=float(DEMO_CONFIG["ema_alpha"]),
        step=0.05,
    )
    target_fps = st.slider("Playback Target FPS", min_value=10, max_value=60, value=22, step=1)
    loop_playback = st.checkbox("Loop Video / Trial", value=True)

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        start_clicked = st.button("▶ Start", type="primary", use_container_width=True)
    with col_btn2:
        stop_clicked = st.button("⏹ Stop", use_container_width=True)

    if st.button("🗑 Clear Fall Log", use_container_width=True):
        post_api(API_BASE_URL, "/api/clear_logs")

    if start_clicked:
        payload = {
            "source_type": source_type,
            "model_type": model_type,
            "use_fe": use_fe,
            "checkpoint_name": checkpoint_name,
            "webcam_id": webcam_id,
            "video_path": video_path if video_path else None,
            "trial_key": trial_key,
            "split": split_sel,
            "fall_threshold": fall_threshold,
            "infer_stride": infer_stride,
            "ema_alpha": ema_alpha,
            "target_fps": float(target_fps),
            "loop": loop_playback,
            "yolo_weights": yolo_weights,
            "mp_variant": mp_variant,
            "rot_tta": rot_tta,
        }
        ok, res = post_api(API_BASE_URL, "/api/start", payload=payload)
        if not ok:
            st.error(f"Start failed: {res}")

    if stop_clicked:
        ok, res = post_api(API_BASE_URL, "/api/stop")
        if not ok:
            st.error(f"Stop failed: {res}")


# ==================== MAIN 3-TAB DASHBOARD ====================

tab_demo, tab_eval, tab_train = st.tabs(
    [
        "🎥 Real-time Demo",
        "📊 Evaluation & Ablation (4 Combos)",
        "⚙️ Training & Hyperparameter Tuning",
    ]
)


# -------------------- TAB 1: REAL-TIME DEMO --------------------

@st.fragment(run_every=0.25)
def render_alert_banner() -> None:
    tel = fetch_telemetry(API_BASE_URL)
    if tel is None:
        st.markdown(
            '<div class="idle-status-banner">Waiting for FastAPI telemetry...</div>',
            unsafe_allow_html=True,
        )
        return

    if tel.get("last_error"):
        st.error(f"Engine Error: {html.escape(str(tel['last_error']))}")

    if tel.get("is_fall_alert"):
        fall_pct = tel.get("fall_prob", 0.0) * 100.0
        st.markdown(
            f'<div class="fall-alert-banner">🚨 CẢNH BÁO: PHÁT HIỆN TÉ NGÃ! (Fall Prob: {fall_pct:.1f}%)</div>',
            unsafe_allow_html=True,
        )
    elif tel.get("is_running"):
        pred_cls = str(tel.get("predicted_class", "waiting")).replace("_", " ").upper()
        pred_pct = tel.get("predicted_prob", 0.0) * 100.0
        st.markdown(
            f'<div class="safe-status-banner">✅ Trạng thái bình thường — Hành động: {pred_cls} ({pred_pct:.1f}%)</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="idle-status-banner">⏸ Pipeline đang tạm dừng — Nhấn ▶ Start ở thanh bên để chạy demo</div>',
            unsafe_allow_html=True,
        )


@st.fragment(run_every=0.25)
def render_right_telemetry_panel() -> None:
    tel = fetch_telemetry(API_BASE_URL)
    if tel is None:
        st.warning("Unable to poll /api/telemetry.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("FPS", f"{tel.get('fps', 0.0):.1f}")
    m2.metric("Buffer", f"{tel.get('buffer_size', 0)}/{tel.get('window_size', 36)}")
    m3.metric("Fall Prob", f"{tel.get('fall_prob', 0.0) * 100:.1f}%")
    gt = tel.get("ground_truth_class") or "Live"
    m4.metric("Ground Truth", str(gt).upper())

    ckpt_meta = tel.get("checkpoint_meta") or {}
    if tel.get("checkpoint_loaded"):
        meta_parts = ["Loaded"]
        if ckpt_meta.get("epoch") is not None:
            meta_parts.append(f"Epoch {ckpt_meta['epoch']}")
        if ckpt_meta.get("val_macro_f1") is not None:
            meta_parts.append(f"Val F1: {float(ckpt_meta['val_macro_f1']) * 100:.2f}%")
        if ckpt_meta.get("test_macro_f1_pct") is not None:
            meta_parts.append(f"Test F1: {float(ckpt_meta['test_macro_f1_pct']):.2f}%")
        hyper = ckpt_meta.get("training_hyperparameters") or {}
        if hyper.get("lr") is not None:
            meta_parts.append(f"lr={hyper['lr']}")
        ckpt_badge = " | ".join(meta_parts)
    else:
        ckpt_badge = "Untrained Fallback"

    st.caption(
        f"Active: `{tel.get('model_type', '').upper()}` | "
        f"`use_fe={tel.get('use_fe')}` ({tel.get('feature_dim')} dims) | "
        f"Checkpoint: `{tel.get('checkpoint_name')}` ({ckpt_badge}) | "
        f"Device: `{tel.get('device')}`"
    )

    probs = tel.get("probs", {c: 0.0 for c in CLASSES})
    fall_thresh = float(tel.get("fall_threshold", DEMO_CONFIG["fall_threshold"]))
    st.plotly_chart(
        build_probability_chart(probs, fall_thresh),
        use_container_width=True,
        key="har_prob_bar_chart",
    )

    attn_weights = tel.get("attn_weights", [])
    if attn_weights:
        st.plotly_chart(
            build_attention_chart(attn_weights),
            use_container_width=True,
            key="har_attn_chart",
        )

    st.subheader("📋 Bảng Log Sự Kiện Té Ngã")
    logs = tel.get("fall_logs", [])
    if logs:
        df_logs = pd.DataFrame(logs)
        render_table(df_logs, height=200)
    else:
        st.info("Chưa ghi nhận sự kiện té ngã nào.")


with tab_demo:
    left_col, right_col = st.columns([1.25, 1.0], gap="large")
    with left_col:
        render_alert_banner()
        # Keep MJPEG <img> outside @st.fragment so browser never reloads the stream every 0.25s
        st.markdown(
            f"""
            <div class="video-frame-wrapper">
                <img src="{API_BASE_URL}/api/video_feed" width="100%" alt="Real-time HAR Video Stream"/>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        render_right_telemetry_panel()


# -------------------- TAB 2: EVALUATION & ABLATION --------------------

with tab_eval:
    eval_data = fetch_evaluation(API_BASE_URL)
    if not eval_data or not eval_data.get("available"):
        st.warning("Chưa tìm thấy dữ liệu đánh giá trong `results/evaluation/`. Hãy chạy `python training/evaluate.py` trước.")
    else:
        metrics_rows = eval_data.get("metrics_comparison", [])
        by_combo = {r["combo_name"]: r for r in metrics_rows}
        y_fe = by_combo.get("yolo_fe", {})
        y_nofe = by_combo.get("yolo_no_fe", {})
        m_fe = by_combo.get("mediapipe_fe", {})

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Best Model: YOLO (With FE)",
            f"{y_fe.get('macro_f1_pct', 0.0):.2f}% Macro F1",
            f"Overall Acc: {y_fe.get('overall_accuracy_pct', 0.0):.2f}%",
        )
        delta_yolo_fe = (y_fe.get("macro_f1_pct", 0.0) - y_nofe.get("macro_f1_pct", 0.0))
        k2.metric(
            "FE Gain on YOLO",
            f"+{delta_yolo_fe:.2f} pp",
            f"{y_nofe.get('macro_f1_pct', 0.0):.2f}% → {y_fe.get('macro_f1_pct', 0.0):.2f}%",
        )
        m_nofe = by_combo.get("mediapipe_no_fe", {})
        delta_mp_fe = (m_fe.get("macro_f1_pct", 0.0) - m_nofe.get("macro_f1_pct", 0.0))
        k3.metric(
            "FE Gain on MediaPipe",
            f"+{delta_mp_fe:.2f} pp",
            f"{m_nofe.get('macro_f1_pct', 0.0):.2f}% → {m_fe.get('macro_f1_pct', 0.0):.2f}%",
        )
        delta_backbone = (y_fe.get("macro_f1_pct", 0.0) - m_fe.get("macro_f1_pct", 0.0))
        k4.metric(
            "YOLO FE vs MediaPipe FE",
            f"+{delta_backbone:.2f} pp",
            f"Test Samples: {y_fe.get('num_test_samples', 3501)}",
        )

        st.subheader("1. So sánh 4 Tổ hợp Mô hình trên Tập Test (Subjects 16–17)")
        if metrics_rows:
            df_cmp = pd.DataFrame(metrics_rows)[
                [
                    "combo_id",
                    "display_name",
                    "input_dim",
                    "num_params",
                    "best_epoch",
                    "val_macro_f1_pct",
                    "overall_accuracy_pct",
                    "macro_precision_pct",
                    "macro_recall_pct",
                    "macro_f1_pct",
                    "fall_precision_pct",
                    "fall_recall_pct",
                    "fall_f1_pct",
                ]
            ]
            render_table(df_cmp)
            st.plotly_chart(
                build_combo_comparison_chart(metrics_rows),
                use_container_width=True,
                key="eval_combo_cmp_chart",
            )

        st.subheader("2. Hiệu năng F1-Score theo Từng Hành động (7 Classes)")
        per_class_rows = eval_data.get("per_class_metrics", [])
        if per_class_rows:
            st.plotly_chart(
                build_per_class_f1_chart(per_class_rows),
                use_container_width=True,
                key="eval_per_class_chart",
            )

        st.subheader("3. Ma trận Nhầm lẫn (Confusion Matrix 7×7)")
        cm_col1, cm_col2 = st.columns([1, 2])
        with cm_col1:
            cm_combo = st.selectbox(
                "Chọn Combo xem Confusion Matrix",
                options=["yolo_fe", "yolo_no_fe", "mediapipe_fe", "mediapipe_no_fe"],
                format_func=lambda cid: COMBO_LABELS.get(cid, cid),
                key="eval_cm_combo",
            )
        with cm_col2:
            cm_mode = st.radio(
                "Chế độ hiển thị",
                options=["Normalized (%)", "Raw Counts"],
                horizontal=True,
                key="eval_cm_mode",
            )
        is_norm = cm_mode == "Normalized (%)"
        cm_dict = (
            eval_data.get("confusion_matrices_normalized", {})
            if is_norm
            else eval_data.get("confusion_matrices_counts", {})
        )
        matrix = cm_dict.get(cm_combo)
        if matrix:
            st.plotly_chart(
                build_confusion_matrix_chart(matrix, normalized=is_norm),
                use_container_width=True,
                key="eval_cm_heatmap",
            )
        with st.expander("🖼️ Xem ảnh tổng hợp Confusion Matrix 2×2 (4 Combos)"):
            fig_cm2x2 = fetch_figure_bytes(API_BASE_URL, "confusion_matrices_2x2.png")
            if fig_cm2x2:
                st.image(fig_cm2x2, use_container_width=True)
            else:
                st.info("Không tìm thấy file confusion_matrices_2x2.png.")

        st.subheader("4. Temporal Attention Alignment vs Motion Peak (Trial `sub17_act01_trial02`)")
        ta = eval_data.get("temporal_attention", {})
        if ta:
            ta_rows = []
            for key in ("yolo_fe", "mediapipe_fe"):
                item = ta.get(key)
                if item:
                    ta_rows.append(
                        {
                            "Mô hình": item.get("display_name"),
                            "Window": f"[{item.get('window_start')}, {item.get('window_end')})",
                            "Motion Peak Frame": item.get("motion_peak_frame"),
                            "Attention Peak Frame": item.get("attn_peak_global_frame"),
                            "Độ lệch (frames)": item.get("offset_frames"),
                            "Độ lệch (s @18fps)": round(float(item.get("abs_offset_sec", 0.0)), 3),
                            "Pred": item.get("pred_class"),
                            "P(fall)": round(float(item.get("fall_prob", 0.0)), 4),
                        }
                    )
            if ta_rows:
                render_table(pd.DataFrame(ta_rows))

            fig_c1, fig_c2 = st.columns(2)
            with fig_c1:
                b_yolo = fetch_figure_bytes(API_BASE_URL, "attention_fall_peak.png")
                if b_yolo:
                    st.image(b_yolo, caption="YOLO (With FE) — Attention vs Motion Peak", use_container_width=True)
            with fig_c2:
                b_mp = fetch_figure_bytes(API_BASE_URL, "attention_fall_peak_mediapipe.png")
                if b_mp:
                    st.image(b_mp, caption="MediaPipe (With FE) — Attention vs Motion Peak", use_container_width=True)

        ablation_md = eval_data.get("ablation_markdown", "")
        if ablation_md:
            with st.expander("📄 Xem toàn văn báo cáo Ablation Analysis (`ablation_analysis.md`)"):
                st.markdown(ablation_md)


# -------------------- TAB 3: TRAINING & TUNING --------------------

with tab_train:
    tuning_data = fetch_tuning(API_BASE_URL)
    training_data = fetch_training(API_BASE_URL)

    st.subheader("1. Tinh chỉnh Siêu tham số (Hyperparameter Tuning — 6 Configs × 4 Combos)")
    if tuning_data and tuning_data.get("available"):
        t_sum = tuning_data.get("summary", {})
        sel_cfg = t_sum.get("selected_config", {})
        budget = t_sum.get("budget", {})

        tk1, tk2, tk3, tk4 = st.columns(4)
        tk1.metric("Cấu hình được chọn", str(sel_cfg.get("config_id", "-")))
        tk2.metric("Mean Val Macro F1", f"{float(sel_cfg.get('mean_val_macro_f1', 0.0)) * 100:.2f}%")
        tk3.metric("Learning Rate / WD", f"{sel_cfg.get('lr', '-')} / {sel_cfg.get('weight_decay', '-')}")
        tk4.metric("Class Weights", str(sel_cfg.get("class_weights", False)))

        st.caption(
            f"Ngân sách Tuning: {budget.get('num_configs', 6)} cấu hình × {budget.get('num_combos', 4)} combos, "
            f"{budget.get('epochs', 25)} epochs (patience={budget.get('patience', 10)}), "
            f"tiêu chí chọn: `{budget.get('selection_metric', 'mean_val_macro_f1')}`."
        )

        ranking_rows = tuning_data.get("ranking", [])
        if ranking_rows:
            st.plotly_chart(
                build_tuning_ranking_chart(ranking_rows),
                use_container_width=True,
                key="tuning_ranking_chart",
            )
            df_rank = pd.DataFrame(ranking_rows).copy()
            for col in ("mean_val_macro_f1", "min_val_macro_f1", "std_val_macro_f1", "mean_val_accuracy"):
                if col in df_rank.columns:
                    df_rank[col] = (df_rank[col].astype(float) * 100.0).round(2)
            render_table(df_rank)
    else:
        st.info("Chưa có dữ liệu Tuning trong `results/tuning/`.")

    st.divider()
    st.subheader("2. Đường cong Huấn luyện (Learning Curves — 4 Combos với `cfg3_lr_3e3`)")
    if training_data and training_data.get("available"):
        combos_data = training_data.get("combos", {})
        lc_col1, lc_col2 = st.columns([2, 1])
        with lc_col1:
            selected_lc_combos = st.multiselect(
                "Chọn các Combo so sánh",
                options=["yolo_fe", "yolo_no_fe", "mediapipe_fe", "mediapipe_no_fe"],
                default=["yolo_fe", "yolo_no_fe", "mediapipe_fe", "mediapipe_no_fe"],
                format_func=lambda cid: COMBO_LABELS.get(cid, cid),
            )
        with lc_col2:
            metric_choice = st.selectbox(
                "Chỉ số theo Epoch",
                options=[
                    ("val_macro_f1", "Validation Macro F1"),
                    ("val_loss", "Validation Loss"),
                    ("train_macro_f1", "Train Macro F1"),
                    ("train_loss", "Train Loss"),
                    ("grad_norm", "Gradient Norm"),
                ],
                format_func=lambda item: item[1],
            )

        if selected_lc_combos:
            st.plotly_chart(
                build_learning_curves_chart(
                    combos_data,
                    selected_lc_combos,
                    metric_choice[0],
                    metric_choice[1],
                ),
                use_container_width=True,
                key="train_lc_chart",
            )

        summary_rows = []
        for cid in ("yolo_fe", "yolo_no_fe", "mediapipe_fe", "mediapipe_no_fe"):
            s = combos_data.get(cid, {}).get("summary", {})
            if not s:
                continue
            hp = s.get("hyperparameters", {})
            summary_rows.append(
                {
                    "Combo": s.get("display_name", cid),
                    "Input Dim": s.get("input_dim"),
                    "Params": s.get("param_counts", {}).get("total"),
                    "Epochs": f"{s.get('best_epoch')} / {s.get('epochs_completed')}",
                    "Best Val F1 (%)": round(float(s.get("best_val_macro_f1", 0.0)) * 100.0, 2),
                    "Best Val Loss": round(float(s.get("best_val_loss", 0.0)), 4),
                    "Mean Grad Norm": round(float(s.get("mean_grad_norm", 0.0)), 3),
                    "Train Time (s)": round(float(s.get("total_train_time_sec", 0.0)), 1),
                    "LR / WD": f"{hp.get('lr')} / {hp.get('weight_decay')}",
                }
            )
        if summary_rows:
            render_table(pd.DataFrame(summary_rows))

        with st.expander("🖼️ Xem ảnh Learning Curves gốc của từng Combo"):
            img_cols = st.columns(2)
            for idx, cid in enumerate(("yolo_fe", "yolo_no_fe", "mediapipe_fe", "mediapipe_no_fe")):
                fig_name = combos_data.get(cid, {}).get("learning_curve_figure")
                if not fig_name:
                    continue
                img_bytes = fetch_figure_bytes(API_BASE_URL, fig_name)
                if img_bytes:
                    with img_cols[idx % 2]:
                        st.image(img_bytes, caption=COMBO_LABELS.get(cid, cid), use_container_width=True)
    else:
        st.info("Chưa có dữ liệu Training trong `results/training/`.")
