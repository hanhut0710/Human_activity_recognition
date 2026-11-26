"""
training/metrics.py

Standardized evaluation metrics for 7-class Human Activity Recognition
and Fall Detection using fixed class order (0..6) and zero_division=0.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.Config import CLASSES, FALL_CLASS_IDX, NUM_CLASSES  # noqa: E402

LABEL_INDICES = list(range(NUM_CLASSES))


def _to_1d_int_array(values: Iterable[int]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Cannot compute metrics on empty label array.")
    return arr


def compute_epoch_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
) -> Dict[str, float]:
    """
    Compute full-epoch Accuracy and Macro F1 with fixed labels 0..6.
    Never average batch-level F1 scores.
    """
    yt = _to_1d_int_array(y_true)
    yp = _to_1d_int_array(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch between y_true {yt.shape} and y_pred {yp.shape}.")

    acc = float(accuracy_score(yt, yp))
    macro_f1 = float(
        f1_score(
            yt,
            yp,
            labels=LABEL_INDICES,
            average="macro",
            zero_division=0,
        )
    )
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
    }


def compute_classification_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
) -> Dict[str, float]:
    """
    Compute all 7 required metrics (returned in [0.0, 1.0]):
    - overall_accuracy
    - macro_precision
    - macro_recall
    - macro_f1
    - fall_precision
    - fall_recall
    - fall_f1
    """
    yt = _to_1d_int_array(y_true)
    yp = _to_1d_int_array(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch between y_true {yt.shape} and y_pred {yp.shape}.")

    overall_accuracy = float(accuracy_score(yt, yp))
    prec, rec, f1, _ = precision_recall_fscore_support(
        yt,
        yp,
        labels=LABEL_INDICES,
        average=None,
        zero_division=0,
    )

    return {
        "overall_accuracy": overall_accuracy,
        "macro_precision": float(np.mean(prec)),
        "macro_recall": float(np.mean(rec)),
        "macro_f1": float(np.mean(f1)),
        "fall_precision": float(prec[FALL_CLASS_IDX]),
        "fall_recall": float(rec[FALL_CLASS_IDX]),
        "fall_f1": float(f1[FALL_CLASS_IDX]),
    }


def compute_per_class_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
) -> pd.DataFrame:
    """
    Compute per-class Precision, Recall, F1, and Support in fixed class order (0..6).
    """
    yt = _to_1d_int_array(y_true)
    yp = _to_1d_int_array(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch between y_true {yt.shape} and y_pred {yp.shape}.")

    prec, rec, f1, sup = precision_recall_fscore_support(
        yt,
        yp,
        labels=LABEL_INDICES,
        average=None,
        zero_division=0,
    )
    rows = []
    for idx, cls_name in enumerate(CLASSES):
        rows.append(
            {
                "class_idx": idx,
                "class_name": cls_name,
                "precision": float(prec[idx]),
                "recall": float(rec[idx]),
                "f1": float(f1[idx]),
                "support": int(sup[idx]),
            }
        )
    return pd.DataFrame(rows)


def compute_confusion_matrix(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    normalize: Optional[str] = None,
) -> np.ndarray:
    """
    Compute 7x7 confusion matrix with fixed labels 0..6.
    normalize: None (raw counts) or 'true' (row-normalized by true class).
    """
    yt = _to_1d_int_array(y_true)
    yp = _to_1d_int_array(y_pred)
    cm = confusion_matrix(yt, yp, labels=LABEL_INDICES)
    if normalize is None:
        return cm.astype(np.int64)
    if normalize == "true":
        row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
        return np.divide(
            cm.astype(np.float64),
            row_sums,
            out=np.zeros_like(cm, dtype=np.float64),
            where=row_sums > 0,
        )
    raise ValueError(f"Unsupported normalize mode: {normalize!r}. Use None or 'true'.")
