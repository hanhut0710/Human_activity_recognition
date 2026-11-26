"""
training/__init__.py

Shared training, metrics, plotting, and evaluation utilities for Section 2
(4-Combo BiLSTM HAR & Fall Detection experiments).
"""

from training.utils import (
    COMBO_SPECS,
    compute_class_weights,
    count_parameters,
    get_alias_checkpoint_path,
    get_checkpoint_path,
    get_combo_name,
    get_evaluation_output_dir,
    get_training_output_dir,
    load_json,
    parse_bool_flag,
    resolve_device,
    save_json,
    set_seed,
    to_json_safe,
)
from training.metrics import (
    LABEL_INDICES,
    compute_classification_metrics,
    compute_confusion_matrix,
    compute_epoch_metrics,
    compute_per_class_metrics,
)

__all__ = [
    "COMBO_SPECS",
    "LABEL_INDICES",
    "compute_class_weights",
    "compute_classification_metrics",
    "compute_confusion_matrix",
    "compute_epoch_metrics",
    "compute_per_class_metrics",
    "count_parameters",
    "get_alias_checkpoint_path",
    "get_checkpoint_path",
    "get_combo_name",
    "get_evaluation_output_dir",
    "get_training_output_dir",
    "load_json",
    "parse_bool_flag",
    "resolve_device",
    "save_json",
    "set_seed",
    "to_json_safe",
]
