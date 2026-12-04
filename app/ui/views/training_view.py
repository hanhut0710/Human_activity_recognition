"""
app/ui/views/training_view.py

Training & Hyperparameter Tuning view (lazy-loaded only when selected).
Displays 6-config hyperparameter tuning ranking, multi-combo learning curves,
and training summary tables.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui.api_client import fetch_figure_bytes, fetch_training, fetch_tuning
from app.ui.components.charts import (
    COMBO_LABELS,
    build_learning_curves_chart,
    build_tuning_ranking_chart,
)
from app.ui.components.tables import render_table


def render_training_view() -> None:
    tuning_data = fetch_tuning()
    training_data = fetch_training()

    st.subheader("Hyperparameter Tuning (6 Configurations × 2 Combos)")
    if tuning_data and tuning_data.get("ranking"):
        ranking_rows = tuning_data["ranking"]
        best_cfg = ranking_rows[0]
        tk1, tk2, tk3, tk4 = st.columns(4)
        tk1.metric("Winning Config", str(best_cfg.get("config_id", "cfg3_lr_3e3")))
        tk2.metric("Learning Rate", f"{best_cfg.get('lr', 0.003)}")
        tk3.metric("Mean Val Macro F1", f"{float(best_cfg.get('mean_val_macro_f1', 0.0)) * 100:.2f}%")
        tk4.metric("Best Epochs (YOLO / MP)", "39 / 33")

        t_col1, t_col2 = st.columns([1.2, 1.0])
        with t_col1:
            st.plotly_chart(
                build_tuning_ranking_chart(ranking_rows),
                width="stretch",
                key="tuning_rank_chart",
            )
        with t_col2:
            df_rank = pd.DataFrame(ranking_rows)
            for col in ("mean_val_macro_f1", "yolo_fe_val_f1", "mediapipe_fe_val_f1"):
                if col in df_rank.columns:
                    df_rank[col] = (df_rank[col].astype(float) * 100.0).round(2)
            render_table(df_rank, height=310)
    else:
        st.info("No hyperparameter tuning summary found in `results/tuning/`.")

    st.divider()
    st.subheader("Multi-Combo Training & Validation Learning Curves")
    if training_data and training_data.get("combos"):
        combos_data = training_data["combos"]
        metric_options = {
            "val_macro_f1": "Validation Macro F1",
            "train_macro_f1": "Train Macro F1",
            "val_loss": "Validation Loss",
            "train_loss": "Train Loss",
            "val_accuracy": "Validation Accuracy",
            "lr": "Learning Rate",
        }
        lc_c1, lc_c2 = st.columns([1.2, 1.8])
        with lc_c1:
            metric_key = st.selectbox(
                "Metric to Plot",
                options=list(metric_options.keys()),
                format_func=lambda k: metric_options[k],
                key="lc_metric_sel",
            )
        with lc_c2:
            selected_combos = st.multiselect(
                "Select Combinations",
                options=list(combos_data.keys()),
                default=list(combos_data.keys()),
                format_func=lambda cid: COMBO_LABELS.get(cid, cid),
                key="lc_combos_sel",
            )

        if selected_combos:
            st.plotly_chart(
                build_learning_curves_chart(
                    combos_data=combos_data,
                    selected_combos=selected_combos,
                    metric_key=metric_key,
                    metric_label=metric_options[metric_key],
                ),
                width="stretch",
                key="train_lc_chart",
            )

        summary_rows = []
        for cid, entry in combos_data.items():
            s = entry.get("summary") or {}
            if s:
                row = {"combination": COMBO_LABELS.get(cid, cid)}
                for k in ("best_epoch", "epochs_ran", "best_val_macro_f1", "best_val_accuracy", "num_params", "input_dim"):
                    if k in s:
                        row[k] = s[k]
                summary_rows.append(row)
        if summary_rows:
            st.markdown("**Training Summary Table**")
            df_tr = pd.DataFrame(summary_rows)
            for col in ("best_val_macro_f1", "best_val_accuracy"):
                if col in df_tr.columns:
                    df_tr[col] = (df_tr[col].astype(float) * 100.0).round(2)
            render_table(df_tr)

        with st.expander("View Original Training Learning Curves PNGs"):
            p1, p2 = st.columns(2)
            with p1:
                for fn in ("learning_curves_yolo_fe.png", "learning_curves_yolo_no_fe.png"):
                    b = fetch_figure_bytes(fn)
                    if b:
                        st.image(b, caption=fn, width="stretch")
            with p2:
                for fn in ("learning_curves_mediapipe_fe.png", "learning_curves_mediapipe_no_fe.png"):
                    b = fetch_figure_bytes(fn)
                    if b:
                        st.image(b, caption=fn, width="stretch")
    else:
        st.info("No training history found in `results/training/`.")
