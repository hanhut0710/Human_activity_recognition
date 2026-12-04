"""
app/ui/components/sidebar.py

Sidebar controls for selecting Model Combo, Video Source, and Real-time Thresholds.
Uses server-side filtered /api/catalog/trials so the dropdowns stay instant.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import streamlit as st

from config.Config import CLASSES, DEMO_CONFIG
from app.ui.api_client import fetch_trials, post_stream_action, upload_video_file


def render_sidebar(catalog: Dict[str, Any]) -> None:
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
        live_pose_on_trial = False
        yolo_weights = "yolo11m-pose.pt"
        mp_variant = "full"
        rot_tta = False

        if source_type == "upfall_trial":
            split_sel = st.selectbox("Dataset Split", options=["test", "valid", "train"], index=0)
            filter_cls = st.selectbox(
                "Filter Activity Class",
                options=["all"] + CLASSES,
                index=1 if "fall" in CLASSES else 0,
            )
            filtered_trials = fetch_trials(model_type=model_type, split=split_sel, class_name=filter_cls)
            if filtered_trials:
                trial_keys = [t["trial_key"] for t in filtered_trials]
                featured_key = catalog.get("featured_trial_key", "sub17_act01_trial02")
                default_trial_idx = trial_keys.index(featured_key) if featured_key in trial_keys else 0
                trial_map = {
                    t["trial_key"]: (
                        f"★ {t['trial_key']} — {t['activity_name']} ({t['n_frames']}f)"
                        if t["trial_key"] == featured_key
                        else f"{t['trial_key']} — {t['activity_name']} ({t['n_frames']}f)"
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

            live_pose_on_trial = st.checkbox(
                "Run Live Pose Detection on Trial (Slower)",
                value=False,
                help="Tắt (Mặc định): chạy Fast Hybrid Mode từ keypoints.npy đạt 25-30 FPS tức thì.",
            )

        elif source_type == "webcam":
            webcam_id = int(st.number_input("Webcam Device ID", min_value=0, max_value=10, value=0, step=1))
        else:
            uploaded_file = st.file_uploader("Upload Video File", type=["mp4", "avi", "mov", "mkv"])
            if uploaded_file is not None and st.session_state.get("last_uploaded_name") != uploaded_file.name:
                ok, res = upload_video_file(uploaded_file.name, uploaded_file.getvalue())
                if ok:
                    st.session_state["uploaded_video_path"] = res["video_path"]
                    st.session_state["last_uploaded_name"] = uploaded_file.name
                else:
                    st.error(f"Upload failed: {res}")
            video_path = st.text_input("Or Local Video Path", value=st.session_state.get("uploaded_video_path", ""))

        if source_type in ("webcam", "file") or live_pose_on_trial:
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
        fall_confirm_count = st.slider(
            "Consecutive Hits to Confirm Fall",
            min_value=1,
            max_value=5,
            value=int(DEMO_CONFIG.get("fall_confirm_count", 2)),
            step=1,
        )
        latch_fall_alert = st.checkbox(
            "Latch Fall Alert Until End of Video",
            value=bool(DEMO_CONFIG.get("latch_fall_alert", True)),
            help="Giữ cờ báo động đỏ đến cuối video (hoặc cho đến khi bấm Reset Alert với Live Webcam).",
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
            start_clicked = st.button("▶ Start", type="primary", width="stretch")
        with col_btn2:
            stop_clicked = st.button("⏹ Stop", width="stretch")

        col_act1, col_act2 = st.columns(2)
        with col_act1:
            if st.button("🔄 Reset Alert", width="stretch"):
                post_stream_action("reset-alert")
        with col_act2:
            if st.button("🗑 Clear Log", width="stretch"):
                post_stream_action("clear-logs")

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
                "fall_confirm_count": fall_confirm_count,
                "latch_fall_alert": latch_fall_alert,
                "infer_stride": infer_stride,
                "ema_alpha": ema_alpha,
                "target_fps": float(target_fps),
                "loop": loop_playback,
                "live_pose_on_trial": live_pose_on_trial,
                "yolo_weights": yolo_weights,
                "mp_variant": mp_variant,
                "rot_tta": rot_tta,
            }
            ok, res = post_stream_action("start", payload=payload)
            if ok:
                tel = res.get("telemetry", {})
                st.session_state["stream_version"] = tel.get("stream_version", 0)
            else:
                st.error(f"Start failed: {res}")

        if stop_clicked:
            ok, res = post_stream_action("stop")
            if not ok:
                st.error(f"Stop failed: {res}")
