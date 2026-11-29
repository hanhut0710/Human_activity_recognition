"""
app/ui/streamlit_app.py

Streamlit Web Dashboard for Real-time Human Activity Recognition & Fall Detection.
- Embeds the FastAPI MJPEG stream directly via <img src="http://localhost:8000/api/video_feed">
  outside the polling fragment so video playback remains smooth (>= 20 FPS).
- Polls /api/telemetry every 0.25s to update the flashing fall alert banner,
  7-class Horizontal Bar Chart, Temporal Attention curve, and Fall Event Log table.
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
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================== API CLIENT HELPERS ====================

@st.cache_data(ttl=5.0)
def fetch_catalog(api_url: str) -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(f"{api_url}/api/catalog", timeout=2.0)
        if resp.status_code == 200:
            return resp.json()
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


# ==================== HEADER & CATALOG ====================

st.title("🚨 Real-time Human Activity Recognition & Fall Detection")
st.caption(
    "FastAPI MJPEG Stream + BiLSTM Temporal Attention | 4 Experiment Combos (YOLO / MediaPipe × FE / No-FE)"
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
    combo_labels = {c["combo_id"]: c["label"] for c in combos}
    combo_ids = [c["combo_id"] for c in combos]

    selected_combo_id = st.selectbox(
        "Model Combination (4 Combos)",
        options=combo_ids,
        format_func=lambda cid: combo_labels.get(cid, cid),
        index=0,
    )
    selected_combo = next((c for c in combos if c["combo_id"] == selected_combo_id), combos[0])
    model_type = selected_combo["model_type"]
    use_fe = selected_combo["use_fe"]

    available_ckpts = catalog.get("checkpoints", [])
    ckpt_options = ["Auto-select by Combo"] + [c["filename"] for c in available_ckpts]
    chosen_ckpt = st.selectbox("Checkpoint (.pt)", options=ckpt_options, index=0)
    checkpoint_name = None if chosen_ckpt == "Auto-select by Combo" else chosen_ckpt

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
            trial_map = {
                t["trial_key"]: f"{t['trial_key']} — {t['activity_name']} ({t['n_frames']} frames)"
                for t in filtered_trials
            }
            trial_key = st.selectbox(
                "Select Trial",
                options=list(trial_map.keys()),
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


# ==================== MAIN 2-COLUMN DASHBOARD ====================

left_col, right_col = st.columns([1.25, 1.0], gap="large")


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

    ckpt_badge = "Loaded" if tel.get("checkpoint_loaded") else "Untrained Fallback"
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
        st.dataframe(df_logs, use_container_width=True, hide_index=True, height=200)
    else:
        st.info("Chưa ghi nhận sự kiện té ngã nào.")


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

