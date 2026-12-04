"""
app/ui/views/live_demo_view.py

Live Demo & Fall Alert view.
Keeps the MJPEG <img> outside @st.fragment so the video never reloads,
and uses a single unified @st.fragment(run_every=0.5) for all telemetry,
alert banner, charts, and fall logs (1 HTTP request / 0.5s via Session).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui.api_client import API_BASE_URL, fetch_telemetry
from app.ui.components.charts import build_attention_chart, build_probability_chart
from app.ui.components.tables import render_table


def _render_alert_banner(tel: dict) -> None:
    if tel.get("is_fall_alert", False):
        latched = bool(tel.get("fall_latched", False))
        peak_pct = float(tel.get("fall_latch_prob", tel.get("fall_prob", 0.0))) * 100.0
        cur_action = str(tel.get("predicted_class", "fall")).replace("_", " ").upper()
        if latched:
            latch_frame = tel.get("fall_latch_frame")
            latch_ts = tel.get("fall_latch_time") or ""
            detail = (
                f"Latched at frame {latch_frame} ({latch_ts}) | "
                f"Peak Fall: {peak_pct:.1f}% | Live Action: {cur_action}"
            )
            title = "⚠ FALL DETECTED — ALERT LATCHED UNTIL END OF VIDEO ⚠"
        else:
            detail = f"Fall Probability: {peak_pct:.1f}% | Live Action: {cur_action}"
            title = "⚠ FALL DETECTED — IMMEDIATE ASSISTANCE REQUIRED ⚠"

        st.markdown(
            f'<div class="fall-banner">{title}'
            f'<div style="font-size:0.82rem;font-weight:500;margin-top:4px;opacity:0.95;">{detail}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    elif tel.get("is_running", False):
        pred = str(tel.get("predicted_class", "buffering")).replace("_", " ").upper()
        conf = float(tel.get("predicted_prob", 0.0)) * 100.0
        st.markdown(
            f'<div class="safe-banner">● MONITORING ACTIVE — Current Activity: {pred} ({conf:.1f}%)</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="idle-banner">STANDBY — Select a model & source in the sidebar, then click ▶ Start.</div>',
            unsafe_allow_html=True,
        )


@st.fragment(run_every=0.5)
def _render_live_telemetry_panel() -> None:
    tel = fetch_telemetry()
    if tel is None:
        st.warning("Waiting for FastAPI telemetry...")
        return

    _render_alert_banner(tel)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("FPS", f"{tel.get('fps', 0.0):.1f}")
    m2.metric("Buffer", f"{tel.get('buffer_size', 0)}/{tel.get('window_size', 36)}")
    m3.metric("Fall Prob", f"{tel.get('fall_prob', 0.0) * 100:.1f}%")
    gt = tel.get("ground_truth_class") or "N/A"
    m4.metric("Ground Truth", str(gt).replace("_", " ").title())

    fe_tag = "With FE" if tel.get("use_fe", True) else "No FE"
    model_label = f"{str(tel.get('model_type', '')).upper()} ({fe_tag}, {tel.get('feature_dim', 0)}D)"
    ckpt_name = tel.get("checkpoint_name") or "N/A"
    total_f = tel.get("total_frames")
    frame_idx = tel.get("frame_idx", 0)
    frame_info = f"{frame_idx}/{total_f}" if total_f else str(frame_idx)
    st.caption(
        f"**Model:** {model_label} (`{ckpt_name}`) | "
        f"**Source:** {tel.get('source_label', 'Idle')} | "
        f"**Frame:** {frame_info}"
    )

    if tel.get("last_error"):
        st.error(f"Engine Error: {tel['last_error']}")

    st.plotly_chart(
        build_probability_chart(
            probs=tel.get("probs", {}),
            fall_threshold=float(tel.get("fall_threshold", 0.45)),
        ),
        width="stretch",
        key="live_prob_chart",
    )

    attn_weights = tel.get("attn_weights", [])
    if attn_weights:
        st.plotly_chart(
            build_attention_chart(attn_weights),
            width="stretch",
            key="live_attn_chart",
        )

    st.markdown("**Recent Fall Event Logs**")
    logs = tel.get("fall_logs", [])
    if logs:
        df_logs = pd.DataFrame(logs)
        cols = [
            c
            for c in ["timestamp", "source", "model", "frame_idx", "fall_prob", "predicted_class"]
            if c in df_logs.columns
        ]
        render_table(df_logs[cols], height=180)
    else:
        st.info("No fall events logged yet.")


def render_live_demo_view() -> None:
    col_vid, col_tel = st.columns([1.4, 1.1], gap="large")

    with col_vid:
        st.subheader("Live Skeleton & Activity Stream")
        stream_ver = st.session_state.get("stream_version", 0)
        stream_url = f"{API_BASE_URL}/api/stream/video-feed?v={stream_ver}"
        st.markdown(
            f"""
            <div style="border-radius:12px; overflow:hidden; border:1px solid #334155; background:#0f172a;">
                <img src="{stream_url}" width="100%" style="display:block;" alt="Live HAR MJPEG Stream"/>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Video MJPEG được stream độc lập từ FastAPI (`GET /api/stream/video-feed`) và không bị reload khi telemetry cập nhật."
        )

    with col_tel:
        st.subheader("Real-Time Inference & Alert Status")
        _render_live_telemetry_panel()
