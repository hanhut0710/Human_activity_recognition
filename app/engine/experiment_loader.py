"""
app/engine/experiment_loader.py

Read-only loader and JSON-safe serializer for Tuấn's Training, Hyperparameter Tuning,
and Evaluation / Ablation artifacts stored under `results/`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = REPO_ROOT / "results"
EVAL_DIR = RESULTS_DIR / "evaluation"
TRAIN_DIR = RESULTS_DIR / "training"
TUNING_DIR = RESULTS_DIR / "tuning"

COMBO_ORDER: List[str] = ["yolo_fe", "yolo_no_fe", "mediapipe_fe", "mediapipe_no_fe"]

ALLOWED_FIGURES: Dict[str, Path] = {
    # Evaluation figures
    "attention_fall_peak.png": EVAL_DIR / "figures" / "attention_fall_peak.png",
    "attention_fall_peak_mediapipe.png": EVAL_DIR / "figures" / "attention_fall_peak_mediapipe.png",
    "cm_mediapipe_fe_counts.png": EVAL_DIR / "figures" / "cm_mediapipe_fe_counts.png",
    "cm_mediapipe_fe_normalized.png": EVAL_DIR / "figures" / "cm_mediapipe_fe_normalized.png",
    "cm_mediapipe_no_fe_counts.png": EVAL_DIR / "figures" / "cm_mediapipe_no_fe_counts.png",
    "cm_mediapipe_no_fe_normalized.png": EVAL_DIR / "figures" / "cm_mediapipe_no_fe_normalized.png",
    "cm_yolo_fe_counts.png": EVAL_DIR / "figures" / "cm_yolo_fe_counts.png",
    "cm_yolo_fe_normalized.png": EVAL_DIR / "figures" / "cm_yolo_fe_normalized.png",
    "cm_yolo_no_fe_counts.png": EVAL_DIR / "figures" / "cm_yolo_no_fe_counts.png",
    "cm_yolo_no_fe_normalized.png": EVAL_DIR / "figures" / "cm_yolo_no_fe_normalized.png",
    "confusion_matrices_2x2.png": EVAL_DIR / "figures" / "confusion_matrices_2x2.png",
    "fall_metrics_comparison.png": EVAL_DIR / "figures" / "fall_metrics_comparison.png",
    "macro_f1_comparison.png": EVAL_DIR / "figures" / "macro_f1_comparison.png",
    # Training learning curves
    "learning_curves_yolo_fe.png": TRAIN_DIR / "yolo_fe" / "learning_curves.png",
    "learning_curves_yolo_no_fe.png": TRAIN_DIR / "yolo_no_fe" / "learning_curves.png",
    "learning_curves_mediapipe_fe.png": TRAIN_DIR / "mediapipe_fe" / "learning_curves.png",
    "learning_curves_mediapipe_no_fe.png": TRAIN_DIR / "mediapipe_no_fe" / "learning_curves.png",
}


def _to_json_safe(value: Any) -> Any:
    """Recursively convert NumPy/Pandas scalars and sanitize NaN/Inf to None."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f_val = float(value)
        return None if (math.isnan(f_val) or math.isinf(f_val)) else f_val
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _to_json_safe(value.tolist())
    return value


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return _to_json_safe(json.load(f))
    except Exception:
        return None


def _read_csv_records(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        df = pd.read_csv(path)
        return _to_json_safe(df.to_dict(orient="records"))
    except Exception:
        return []


def resolve_experiment_figure(figure_name: str) -> Optional[Path]:
    """Resolve an allowed experiment figure filename safely without path traversal."""
    if not figure_name or "/" in figure_name or "\\" in figure_name or ".." in figure_name:
        return None
    target = ALLOWED_FIGURES.get(figure_name)
    if target is None or not target.is_file():
        return None
    return target


def get_combo_benchmark_map() -> Dict[str, Dict[str, Any]]:
    """
    Return benchmark evaluation metrics keyed by combo_name
    ('yolo_no_fe', 'yolo_fe', 'mediapipe_no_fe', 'mediapipe_fe').
    """
    rows = _read_csv_records(EVAL_DIR / "metrics_comparison.csv")
    out: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        combo_name = str(row.get("combo_name", "")).strip()
        if combo_name:
            out[combo_name] = row
    return out


def load_evaluation_bundle() -> Dict[str, Any]:
    """Load evaluation summary, per-class metrics, confusion matrices, and ablation markdown."""
    summary = _read_json_safe(EVAL_DIR / "evaluation_summary.json") or {}
    metrics_comparison = summary.get("metrics_comparison") or _read_csv_records(
        EVAL_DIR / "metrics_comparison.csv"
    )
    per_class_metrics = _read_csv_records(EVAL_DIR / "per_class_metrics.csv")

    ablation_path = EVAL_DIR / "ablation_analysis.md"
    ablation_markdown = ""
    if ablation_path.is_file():
        try:
            ablation_markdown = ablation_path.read_text(encoding="utf-8")
        except Exception:
            ablation_markdown = ""

    available_figures = [name for name, path in ALLOWED_FIGURES.items() if path.is_file()]
    available = bool(metrics_comparison or per_class_metrics or summary)

    return _to_json_safe(
        {
            "available": available,
            "alignment": summary.get("alignment", {}),
            "metrics_comparison": metrics_comparison,
            "per_class_metrics": per_class_metrics,
            "confusion_matrices_counts": summary.get("confusion_matrices_counts", {}),
            "confusion_matrices_normalized": summary.get("confusion_matrices_normalized", {}),
            "temporal_attention": summary.get("temporal_attention", {}),
            "ablation_markdown": ablation_markdown,
            "available_figures": available_figures,
        }
    )


def load_training_bundle() -> Dict[str, Any]:
    """Load training summaries, run configs, and epoch histories for all 4 combos."""
    combos_data: Dict[str, Dict[str, Any]] = {}
    any_found = False

    for combo_id in COMBO_ORDER:
        combo_dir = TRAIN_DIR / combo_id
        summary = _read_json_safe(combo_dir / "training_summary.json")
        run_config = _read_json_safe(combo_dir / "run_config.json")
        history = _read_csv_records(combo_dir / "history.csv")
        fig_name = f"learning_curves_{combo_id}.png"
        has_fig = resolve_experiment_figure(fig_name) is not None

        if summary or run_config or history:
            any_found = True

        combos_data[combo_id] = {
            "combo_id": combo_id,
            "summary": summary or {},
            "run_config": run_config or {},
            "history": history,
            "learning_curve_figure": fig_name if has_fig else None,
        }

    return _to_json_safe({"available": any_found, "combos": combos_data})


def load_tuning_bundle() -> Dict[str, Any]:
    """Load hyperparameter tuning summary, config ranking, and per-combo tuning runs."""
    summary = _read_json_safe(TUNING_DIR / "tuning_summary.json") or {}
    ranking = _read_csv_records(TUNING_DIR / "tuning_config_ranking.csv")
    results = _read_csv_records(TUNING_DIR / "tuning_results.csv")
    available = bool(summary or ranking or results)

    return _to_json_safe(
        {
            "available": available,
            "summary": summary,
            "ranking": ranking,
            "results": results,
        }
    )
