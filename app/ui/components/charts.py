"""
app/ui/components/charts.py

Plotly chart builders for Live Demo probabilities, Temporal Attention,
Evaluation Ablation comparisons, Confusion Matrices, and Learning Curves.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go

from config.Config import CLASSES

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
        height=290,
        margin=dict(l=10, r=42, t=24, b=10),
        xaxis=dict(range=[0, 105], title="Probability (%)", gridcolor="rgba(148, 163, 184, 0.15)"),
        yaxis=dict(title=""),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#e2e8f0", size=12),
    )
    return fig


def build_attention_chart(attn_weights: List[float]) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=list(range(len(attn_weights))),
            y=attn_weights,
            mode="lines",
            fill="tozeroy",
            line=dict(color="#a78bfa", width=2),
            fillcolor="rgba(167, 139, 250, 0.25)",
        )
    )
    fig.update_layout(
        height=145,
        margin=dict(l=10, r=14, t=22, b=16),
        title=dict(text="Temporal Attention Weights (36-frame Window)", font=dict(size=12)),
        xaxis=dict(title="Frame in Window", gridcolor="rgba(148, 163, 184, 0.12)"),
        yaxis=dict(title="Weight", gridcolor="rgba(148, 163, 184, 0.12)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#e2e8f0", size=11),
    )
    return fig


def build_combo_comparison_chart(metrics_rows: List[Dict[str, Any]]) -> go.Figure:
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
