"""
training/utils.py

Helper utilities for reproducibility, device selection, paths, class weights,
sample alignment, and JSON-safe serialization.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.Config import (  # noqa: E402
    CHECKPOINT_BILSTM_DIR,
    CLASSES,
    FEATURE_DIMS,
    NUM_CLASSES,
    RAW_FEATURE_DIMS,
)

COMBO_SPECS: List[Dict[str, Any]] = [
    {
        "combo_id": 1,
        "combo_name": "yolo_no_fe",
        "display_name": "YOLO (No FE)",
        "model_type": "yolo",
        "use_fe": False,
        "input_dim": RAW_FEATURE_DIMS["yolo"],
        "checkpoint_name": "best_bilstm_yolo_no_fe.pt",
        "alias_name": None,
    },
    {
        "combo_id": 2,
        "combo_name": "yolo_fe",
        "display_name": "YOLO (With FE)",
        "model_type": "yolo",
        "use_fe": True,
        "input_dim": FEATURE_DIMS["yolo"],
        "checkpoint_name": "best_bilstm_yolo_fe.pt",
        "alias_name": "best_bilstm_yolo.pt",
    },
    {
        "combo_id": 3,
        "combo_name": "mediapipe_no_fe",
        "display_name": "MediaPipe (No FE)",
        "model_type": "mediapipe",
        "use_fe": False,
        "input_dim": RAW_FEATURE_DIMS["mediapipe"],
        "checkpoint_name": "best_bilstm_mediapipe_no_fe.pt",
        "alias_name": None,
    },
    {
        "combo_id": 4,
        "combo_name": "mediapipe_fe",
        "display_name": "MediaPipe (With FE)",
        "model_type": "mediapipe",
        "use_fe": True,
        "input_dim": FEATURE_DIMS["mediapipe"],
        "checkpoint_name": "best_bilstm_mediapipe_fe.pt",
        "alias_name": "best_bilstm_mediapipe.pt",
    },
]


def get_combo_name(model_type: str, use_fe: bool) -> str:
    """Return canonical combo identifier, e.g. 'yolo_fe' or 'mediapipe_no_fe'."""
    if model_type not in ("yolo", "mediapipe"):
        raise ValueError(f"Unsupported model_type: {model_type!r}. Expected 'yolo' or 'mediapipe'.")
    fe_tag = "fe" if use_fe else "no_fe"
    return f"{model_type}_{fe_tag}"


def get_combo_display_name(model_type: str, use_fe: bool) -> str:
    """Return human-readable display name for plots and tables."""
    backbone = "YOLO" if model_type == "yolo" else "MediaPipe"
    fe_label = "With FE" if use_fe else "No FE"
    return f"{backbone} ({fe_label})"


def get_expected_input_dim(model_type: str, use_fe: bool) -> int:
    """Return expected feature dimension from Config.py."""
    dim_map = FEATURE_DIMS if use_fe else RAW_FEATURE_DIMS
    if model_type not in dim_map:
        raise ValueError(f"Unsupported model_type: {model_type!r}")
    return int(dim_map[model_type])


def get_checkpoint_path(
    model_type: str,
    use_fe: bool,
    checkpoint_dir: Optional[Path] = None,
) -> Path:
    """Return official checkpoint path for the given combo."""
    base = Path(checkpoint_dir) if checkpoint_dir is not None else CHECKPOINT_BILSTM_DIR
    fe_tag = "fe" if use_fe else "no_fe"
    return base / f"best_bilstm_{model_type}_{fe_tag}.pt"


def get_alias_checkpoint_path(
    model_type: str,
    checkpoint_dir: Optional[Path] = None,
) -> Path:
    """Return official FE alias checkpoint path (best_bilstm_{model_type}.pt)."""
    base = Path(checkpoint_dir) if checkpoint_dir is not None else CHECKPOINT_BILSTM_DIR
    return base / f"best_bilstm_{model_type}.pt"


def get_training_output_dir(
    model_type: str,
    use_fe: bool,
    results_root: Optional[Path] = None,
    smoke_test: bool = False,
) -> Path:
    """Return output directory for training artifacts of a combo."""
    combo_name = get_combo_name(model_type, use_fe)
    root = Path(results_root) if results_root is not None else (REPO_ROOT / "results")
    subdir = "smoke_test" if smoke_test else "training"
    return root / subdir / combo_name


def get_evaluation_output_dir(results_root: Optional[Path] = None) -> Path:
    """Return output directory for evaluation artifacts."""
    root = Path(results_root) if results_root is not None else (REPO_ROOT / "results")
    return root / "evaluation"


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Resolve torch.device from 'auto', 'cpu', or 'cuda'."""
    arg = device_arg.lower().strip()
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if arg == "cpu":
        return torch.device("cpu")
    if arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was explicitly requested (--device cuda), but CUDA is not available.")
        return torch.device("cuda")
    raise ValueError(f"Invalid device argument: {device_arg!r}. Choose from 'auto', 'cpu', 'cuda'.")


def parse_bool_flag(value: Any) -> bool:
    """Parse CLI 0|1 (or true|false) boolean flags strictly."""
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("1", "true", "yes"):
        return True
    if s in ("0", "false", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Expected 0 or 1 (boolean flag), got {value!r}")


def compute_class_weights(
    dataset: Any,
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """
    Compute balanced inverse-frequency class weights strictly from Training
    Dataset sliding windows: w_c = N / (num_classes * count_c).
    """
    if getattr(dataset, "split", "train") != "train":
        raise ValueError("Class weights must only be computed from the training dataset.")

    counts = np.zeros(num_classes, dtype=np.float64)
    for sample in dataset.samples:
        cls_idx = int(sample["class_idx"])
        if 0 <= cls_idx < num_classes:
            counts[cls_idx] += 1.0

    if np.any(counts == 0):
        missing = [CLASSES[i] for i in range(num_classes) if counts[i] == 0]
        raise ValueError(f"Cannot compute class weights: zero training windows for classes {missing}.")

    total = float(counts.sum())
    weights = total / (float(num_classes) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts for a model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def extract_sample_identities(dataset: Any) -> List[Dict[str, Any]]:
    """
    Extract traceable sample metadata (trial_key, start_frame, end_frame,
    class_idx, class_name, pad_needed) from a HARDataset instance.
    """
    identities: List[Dict[str, Any]] = []
    for sample in dataset.samples:
        npy_rel = str(sample["npy_rel_path"])
        trial_key = Path(npy_rel).parent.name
        identities.append(
            {
                "trial_key": trial_key,
                "npy_rel_path": npy_rel,
                "start_frame": int(sample["start_frame"]),
                "end_frame": int(sample["end_frame"]),
                "class_idx": int(sample["class_idx"]),
                "class_name": str(sample["class_name"]),
                "pad_needed": int(sample["pad_needed"]),
            }
        )
    return identities


def verify_sample_alignment(
    identities_by_combo: Dict[str, List[Dict[str, Any]]],
) -> Tuple[bool, Dict[str, Any]]:
    """
    Verify that all combos share the exact same sequence of (trial_key,
    start_frame, end_frame, class_idx, pad_needed) samples.
    """
    keys = list(identities_by_combo.keys())
    if not keys:
        return True, {"aligned": True, "counts": {}, "mismatches": []}

    def _to_tuples(items: List[Dict[str, Any]]) -> List[Tuple[str, int, int, int, int]]:
        return [
            (it["trial_key"], it["start_frame"], it["end_frame"], it["class_idx"], it["pad_needed"])
            for it in items
        ]

    ref_key = keys[0]
    ref_tuples = _to_tuples(identities_by_combo[ref_key])
    counts = {k: len(v) for k, v in identities_by_combo.items()}
    mismatches: List[Dict[str, Any]] = []

    for k in keys[1:]:
        cur_tuples = _to_tuples(identities_by_combo[k])
        if cur_tuples != ref_tuples:
            first_diff = None
            for idx, (a, b) in enumerate(zip(ref_tuples, cur_tuples)):
                if a != b:
                    first_diff = {"index": idx, ref_key: a, k: b}
                    break
            mismatches.append(
                {
                    "combo": k,
                    "reference": ref_key,
                    "len_combo": len(cur_tuples),
                    "len_reference": len(ref_tuples),
                    "first_diff": first_diff,
                }
            )

    aligned = len(mismatches) == 0
    return aligned, {
        "aligned": aligned,
        "reference_combo": ref_key,
        "counts": counts,
        "mismatches": mismatches,
    }


def to_json_safe(obj: Any) -> Any:
    """
    Recursively convert objects into pure Python primitives (safe for JSON
    serialization and PyTorch 2.6 weights_only=True checkpoint loading).
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    return str(obj)


def save_json(data: Any, path: Path) -> Path:
    """Save a JSON-safe object to disk with UTF-8 encoding."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_json_safe(data), f, indent=2, ensure_ascii=False)
    return path


def load_json(path: Path) -> Any:
    """Load JSON file from disk."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
