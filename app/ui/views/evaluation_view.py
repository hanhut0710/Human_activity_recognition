"""
app/ui/views/evaluation_view.py

Evaluation & Ablation Study view (lazy-loaded only when selected).
Displays 4-combo metrics, grouped comparison charts, per-class F1,
interactive 7x7 confusion matrices, Temporal Attention analysis, and ablation report.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui.api_client import fetch_evaluation, fetch_figure_bytes
from app.ui.components.charts import (
    COMBO_LABELS,
    build_combo_comparison_chart,
    build_confusion_matrix_chart,
    build_per_class_f1_chart,
)
from app.ui.components.tables import render_table


def render_evaluation_view() -> None:
    eval_data = fetch_evaluation()
    if not eval_data or not eval_data.get("metrics_comparison"):
        st.warning(
            "Không tìm thấy dữ liệu đánh giá trong `results/evaluation/`. "
            "Hãy kiểm tra lại thư mục `results/evaluation/`."
        )
        return

    metrics_rows = eval_data["metrics_comparison"]
    best_row = max(metrics_rows, key=lambda r: float(r.get("macro_f1_pct") or 0.0))

    st.subheader("Official Test-Set Benchmark (Unseen Subjects 16 & 17)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Model Combo", str(best_row.get("display_name", "YOLO (With FE)")))
    k2.metric("Overall Accuracy", f"{float(best_row.get('overall_accuracy_pct') or 0.0):.2f}%")
    k3.metric("Macro F1-Score", f"{float(best_row.get('macro_f1_pct') or 0.0):.2f}%")
    k4.metric("Fall F1-Score", f"{float(best_row.get('fall_f1_pct') or 0.0):.2f}%")

    df_summary = pd.DataFrame(metrics_rows)
    display_cols = [
        ("display_name", "Combination"),
        ("overall_accuracy_pct", "Overall Acc (%)"),
        ("macro_f1_pct", "Macro F1 (%)"),
        ("fall_precision_pct", "Fall Precision (%)"),
        ("fall_recall_pct", "Fall Recall (%)"),
        ("fall_f1_pct", "Fall F1 (%)"),
        ("val_macro_f1_pct", "Val Macro F1 (%)"),
        ("best_epoch", "Best Epoch"),
        ("num_params", "Parameters"),
    ]
    avail_cols = [c for c, _ in display_cols if c in df_summary.columns]
    rename_map = {c: lbl for c, lbl in display_cols if c in df_summary.columns}
    render_table(df_summary[avail_cols].rename(columns=rename_map))

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Overall & Fall Metrics Comparison (4 Combos)**")
        st.plotly_chart(
            build_combo_comparison_chart(metrics_rows),
            width="stretch",
            key="eval_combo_cmp",
        )
    with c_right:
        st.markdown("**Per-Class F1-Score Breakdown (7 Classes)**")
        per_class_rows = eval_data.get("per_class_metrics", [])
        if per_class_rows:
            st.plotly_chart(
                build_per_class_f1_chart(per_class_rows),
                width="stretch",
                key="eval_per_class_f1",
            )

    st.divider()
    st.subheader("Interactive Confusion Matrix (7 × 7)")
    cms_counts = eval_data.get("confusion_matrices_counts", {})
    cms_norm = eval_data.get("confusion_matrices_normalized", {})
    avail_cm_combos = list(cms_norm.keys() or cms_counts.keys())
    if avail_cm_combos:
        cm_c1, cm_c2 = st.columns([2, 1])
        with cm_c1:
            cm_combo = st.selectbox(
                "Select Combination for Confusion Matrix",
                options=avail_cm_combos,
                format_func=lambda cid: COMBO_LABELS.get(cid, cid),
                key="cm_combo_sel",
            )
        with cm_c2:
            cm_norm = st.checkbox("Row-Normalized (%)", value=True, key="cm_norm_chk")

        mat = cms_norm.get(cm_combo) if cm_norm else cms_counts.get(cm_combo)
        if mat:
            st.plotly_chart(
                build_confusion_matrix_chart(mat, normalized=cm_norm),
                width="stretch",
                key="eval_cm_heatmap",
            )

    with st.expander("View Original 2×2 Confusion Matrix PNG (confusion_matrices_2x2.png)"):
        img_bytes = fetch_figure_bytes("confusion_matrices_2x2.png")
        if img_bytes:
            st.image(img_bytes, width="stretch")
        else:
            st.info("Figure not available.")

    st.divider()
    st.subheader("Temporal Attention Analysis")
    temp_attn = eval_data.get("temporal_attention", {})
    if isinstance(temp_attn, dict) and temp_attn:
        attn_rows = []
        for cid, info in temp_attn.items():
            if isinstance(info, dict):
                row = {"combination": COMBO_LABELS.get(cid, cid)}
                for k, v in info.items():
                    if not isinstance(v, (dict, list)):
                        row[k] = v
                attn_rows.append(row)
        if attn_rows:
            render_table(pd.DataFrame(attn_rows))

    a_col1, a_col2 = st.columns(2)
    with a_col1:
        b1 = fetch_figure_bytes("attention_fall_peak.png")
        if b1:
            st.image(b1, caption="YOLO11 (With FE) — Temporal Attention", width="stretch")
    with a_col2:
        b2 = fetch_figure_bytes("attention_fall_peak_mediapipe.png")
        if b2:
            st.image(b2, caption="MediaPipe (With FE) — Temporal Attention", width="stretch")

    ablation_md = eval_data.get("ablation_markdown", "")
    if ablation_md:
        with st.expander("Read Full Ablation Analysis Report (ablation_analysis.md)"):
            st.markdown(ablation_md)
