"""
training/plotting.py

Publication-grade visualization utilities (300 DPI PNG) for:
- Learning curves (Loss, Accuracy, Macro F1 with best epoch marker)
- Confusion matrices (raw counts, row-normalized, and 2x2 combined grid)
- Macro F1 and Fall metrics comparison bar charts
- Temporal Attention vs Fall Motion Peak visualization
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config.Config import CLASSES, TARGET_FPS

# Consistent visual styling
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
    }
)


def plot_learning_curves(
    history_df: pd.DataFrame,
    best_epoch: int,
    title: str,
    save_path: Path,
    dpi: int = 300,
) -> Path:
    """
    Plot Train/Validation Loss, Accuracy, and Macro F1 across epochs,
    marking the best validation Macro F1 epoch. Exports 300 DPI PNG.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = history_df["epoch"].to_numpy()
    best_row = history_df[history_df["epoch"] == best_epoch]
    best_f1 = float(best_row["val_macro_f1"].iloc[0]) if len(best_row) > 0 else float("nan")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 1. Loss
    ax = axes[0]
    ax.plot(epochs, history_df["train_loss"], label="Train Loss", linewidth=2.0, color="#1f77b4")
    ax.plot(epochs, history_df["val_loss"], label="Val Loss", linewidth=2.0, color="#d62728")
    ax.axvline(best_epoch, color="#2ca02c", linestyle="--", linewidth=1.4, label=f"Best Epoch ({best_epoch})")
    ax.set_title("Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    # 2. Accuracy
    ax = axes[1]
    ax.plot(epochs, history_df["train_accuracy"] * 100.0, label="Train Acc", linewidth=2.0, color="#1f77b4")
    ax.plot(epochs, history_df["val_accuracy"] * 100.0, label="Val Acc", linewidth=2.0, color="#d62728")
    ax.axvline(best_epoch, color="#2ca02c", linestyle="--", linewidth=1.4, label=f"Best Epoch ({best_epoch})")
    ax.set_title("Accuracy (%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    # 3. Macro F1
    ax = axes[2]
    ax.plot(epochs, history_df["train_macro_f1"] * 100.0, label="Train Macro F1", linewidth=2.0, color="#1f77b4")
    ax.plot(epochs, history_df["val_macro_f1"] * 100.0, label="Val Macro F1", linewidth=2.0, color="#d62728")
    ax.axvline(
        best_epoch,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.4,
        label=f"Best Epoch ({best_epoch}: {best_f1 * 100:.2f}%)",
    )
    if not np.isnan(best_f1):
        ax.scatter([best_epoch], [best_f1 * 100.0], color="#2ca02c", zorder=5, s=45)
    ax.set_title("Macro F1-Score (%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1 (%)")
    ax.set_ylim(0, 102)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    fig.suptitle(title, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    save_path: Path,
    class_names: Sequence[str] = CLASSES,
    normalized: bool = False,
    dpi: int = 300,
) -> Path:
    """
    Plot a single 7x7 confusion matrix (raw counts or row-normalized).
    Normalized plots always use a fixed [0.0, 1.0] color scale.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 6.4))
    if normalized:
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            xticklabels=class_names,
            yticklabels=class_names,
            square=True,
            linewidths=0.5,
            cbar_kws={"label": "Recall / Row Proportion"},
            ax=ax,
        )
    else:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            square=True,
            linewidths=0.5,
            cbar_kws={"label": "Window Count"},
            ax=ax,
        )

    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.tick_params(axis="x", rotation=35)
    ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_confusion_matrices_grid(
    cms_by_combo: Dict[str, np.ndarray],
    titles_by_combo: Dict[str, str],
    combo_order: Sequence[str],
    save_path: Path,
    class_names: Sequence[str] = CLASSES,
    normalized: bool = True,
    dpi: int = 300,
) -> Path:
    """
    Plot a 2x2 combined confusion matrix grid across the 4 combos using identical
    class ordering and color scale ([0.0, 1.0] when normalized).
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 13))
    axes_flat = axes.flatten()

    for idx, combo_name in enumerate(combo_order[:4]):
        ax = axes_flat[idx]
        cm = cms_by_combo[combo_name]
        title = titles_by_combo.get(combo_name, combo_name)
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f" if normalized else "d",
            cmap="Blues",
            vmin=0.0 if normalized else None,
            vmax=1.0 if normalized else None,
            xticklabels=class_names,
            yticklabels=class_names,
            square=True,
            linewidths=0.4,
            cbar=True,
            cbar_kws={"shrink": 0.82},
            ax=ax,
        )
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.tick_params(axis="x", rotation=35)
        ax.tick_params(axis="y", rotation=0)

    mode_label = "Row-Normalized by True Label" if normalized else "Raw Window Counts"
    fig.suptitle(
        f"Test Confusion Matrices Across 4 BiLSTM Combos ({mode_label})",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_macro_f1_comparison(
    metrics_df: pd.DataFrame,
    save_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot bar chart comparing Test Macro F1 (%) across all 4 combos."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    labels = metrics_df["display_name"].tolist()
    macro_f1 = metrics_df["macro_f1_pct"].to_numpy(dtype=float)
    overall_acc = metrics_df["overall_accuracy_pct"].to_numpy(dtype=float)

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    bars_f1 = ax.bar(x - width / 2, macro_f1, width, label="Macro F1 (%)", color="#1f77b4")
    bars_acc = ax.bar(x + width / 2, overall_acc, width, label="Overall Accuracy (%)", color="#ff7f0e")

    for bars in (bars_f1, bars_acc):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Test Set Macro F1 & Overall Accuracy Comparison (4 Combos)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_fall_metrics_comparison(
    metrics_df: pd.DataFrame,
    save_path: Path,
    dpi: int = 300,
) -> Path:
    """Plot grouped bar chart comparing Fall Precision, Fall Recall, and Fall F1 (%)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    labels = metrics_df["display_name"].tolist()
    prec = metrics_df["fall_precision_pct"].to_numpy(dtype=float)
    rec = metrics_df["fall_recall_pct"].to_numpy(dtype=float)
    f1 = metrics_df["fall_f1_pct"].to_numpy(dtype=float)

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    b1 = ax.bar(x - width, prec, width, label="Fall Precision (%)", color="#2ca02c")
    b2 = ax.bar(x, rec, width, label="Fall Recall / Sensitivity (%)", color="#d62728")
    b3 = ax.bar(x + width, f1, width, label="Fall F1 (%)", color="#9467bd")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Test Set Fall Detection Metrics Comparison (4 Combos)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_temporal_attention_fall_peak(
    global_trial_frames: np.ndarray,
    motion_energy: np.ndarray,
    window_global_frames: np.ndarray,
    attn_weights: np.ndarray,
    motion_peak_frame: int,
    attn_peak_frame: int,
    window_start: int,
    window_end: int,
    trial_info: Dict[str, Any],
    save_path: Path,
    fps: int = TARGET_FPS,
    dpi: int = 300,
) -> Path:
    """
    Plot full-trial kinematic motion energy (top) and Temporal Attention weights
    over the selected Test fall window (bottom), highlighting both the heuristic
    find_fall_motion_peak() frame and the attention peak frame.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    offset_frames = int(attn_peak_frame - motion_peak_frame)
    abs_offset_frames = abs(offset_frames)
    abs_offset_sec = abs_offset_frames / float(fps)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), gridspec_kw={"height_ratios": [1.0, 1.25]})

    # Top: Full trial smoothed motion energy + selected test window
    ax1.plot(global_trial_frames, motion_energy, color="#1f77b4", linewidth=1.8, label="Smoothed Joint Velocity Energy")
    ax1.axvspan(
        window_start,
        window_end - 1,
        color="#ff7f0e",
        alpha=0.18,
        label=f"Selected Test Window [{window_start}, {window_end})",
    )
    ax1.axvline(
        motion_peak_frame,
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
        label=f"Motion Peak Heuristic (frame {motion_peak_frame})",
    )
    ax1.set_title(
        f"Temporal Attention Analysis — {trial_info.get('trial_key')} "
        f"({trial_info.get('activity_name')}, {trial_info.get('display_name')})",
        fontweight="bold",
    )
    ax1.set_xlabel("Global Trial Frame Index")
    ax1.set_ylabel("Mean Joint Speed")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    # Bottom: Temporal attention weights within the selected window
    ax2.bar(
        window_global_frames,
        attn_weights,
        width=0.75,
        color="#1f77b4",
        alpha=0.78,
        label="Temporal Attention Weight (α_t)",
    )
    ax2.plot(window_global_frames, attn_weights, color="#0d3b66", marker="o", markersize=3.5, linewidth=1.2)
    ax2.axvline(
        motion_peak_frame,
        color="#d62728",
        linestyle="--",
        linewidth=2.0,
        label=f"Motion Peak Heuristic (frame {motion_peak_frame})",
    )
    ax2.axvline(
        attn_peak_frame,
        color="#2ca02c",
        linestyle="-.",
        linewidth=2.0,
        label=f"Attention Peak (frame {attn_peak_frame})",
    )

    pred_cls = trial_info.get("pred_class", "?")
    fall_prob = float(trial_info.get("fall_prob", 0.0))
    info_text = (
        f"Pred: {pred_cls} (P(fall) = {fall_prob:.3f})\n"
        f"Offset: {offset_frames:+d} frames (|Δ| = {abs_offset_frames} frames = {abs_offset_sec:.3f} s @ {fps} FPS)"
    )
    ax2.text(
        0.02,
        0.95,
        info_text,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
    )

    ax2.set_xlabel("Global Trial Frame Index (Mapped from Local Window 0..35)")
    ax2.set_ylabel("Attention Weight (α_t)")
    ax2.set_xlim(window_start - 0.8, window_end - 0.2)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    fig.text(
        0.5,
        0.005,
        "Note: find_fall_motion_peak() is a kinematic velocity heuristic, not a ground-truth impact timestamp. "
        "Attention weights provide descriptive evidence only, not causal proof.",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#555555",
    )

    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path
