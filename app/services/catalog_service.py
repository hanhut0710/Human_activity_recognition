"""
app/services/catalog_service.py

In-memory cached catalog for model combos, BiLSTM checkpoints (.pt),
and UP-Fall trial metadata. Eliminates repeated torch.load() and
pandas df.iterrows() calls on every HTTP request.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch

from config.Config import (
    CHECKPOINT_BILSTM_DIR,
    CLASSES,
    DATASET_DIR,
    FEATURE_DIMS,
    KEYPOINTS_DIR,
    RAW_FEATURE_DIMS,
    WINDOW_SIZE,
)
from app.services.experiment_service import ExperimentService

_ALIAS_CHECKPOINTS = {"best_bilstm_yolo.pt", "best_bilstm_mediapipe.pt"}

COMBO_SPECS: Dict[str, Dict[str, Any]] = {
    "yolo_fe": {
        "combo_id": "yolo_fe",
        "label": "Combo 2: YOLO + With FE (178-dim)",
        "model_type": "yolo",
        "use_fe": True,
        "feature_dim": FEATURE_DIMS["yolo"],
        "recommended": True,
        "candidates": ["best_bilstm_yolo_fe.pt", "best_bilstm_yolo.pt"],
    },
    "yolo_no_fe": {
        "combo_id": "yolo_no_fe",
        "label": "Combo 1: YOLO + No FE (102-dim)",
        "model_type": "yolo",
        "use_fe": False,
        "feature_dim": RAW_FEATURE_DIMS["yolo"],
        "recommended": False,
        "candidates": ["best_bilstm_yolo_no_fe.pt"],
    },
    "mediapipe_fe": {
        "combo_id": "mediapipe_fe",
        "label": "Combo 4: MediaPipe + With FE (338-dim)",
        "model_type": "mediapipe",
        "use_fe": True,
        "feature_dim": FEATURE_DIMS["mediapipe"],
        "recommended": False,
        "candidates": ["best_bilstm_mediapipe_fe.pt", "best_bilstm_mediapipe.pt"],
    },
    "mediapipe_no_fe": {
        "combo_id": "mediapipe_no_fe",
        "label": "Combo 3: MediaPipe + No FE (198-dim)",
        "model_type": "mediapipe",
        "use_fe": False,
        "feature_dim": RAW_FEATURE_DIMS["mediapipe"],
        "recommended": False,
        "candidates": ["best_bilstm_mediapipe_no_fe.pt"],
    },
}


def combo_key(model_type: str, use_fe: bool) -> str:
    return f"{model_type}_{'fe' if use_fe else 'no_fe'}"


def _safe_torch_load(path: Path, map_location: str = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def resolve_checkpoint_path(
    model_type: str = "yolo",
    use_fe: bool = True,
    checkpoint_name: Optional[str] = None,
) -> Optional[Path]:
    """Find the best matching checkpoint .pt path on disk, or return None if absent."""
    if checkpoint_name:
        candidate = Path(checkpoint_name)
        if not candidate.is_absolute():
            if Path(candidate.name) != candidate:
                raise ValueError("checkpoint_name must be a checkpoint filename.")
            candidate = CHECKPOINT_BILSTM_DIR / candidate
        if candidate.is_file() and candidate.suffix.lower() == ".pt":
            return candidate
        raise FileNotFoundError(f"Checkpoint not found: {candidate.name}")

    spec = COMBO_SPECS.get(combo_key(model_type, use_fe))
    if spec:
        for fname in spec["candidates"]:
            path = CHECKPOINT_BILSTM_DIR / fname
            if path.is_file():
                return path
    return None


class CatalogService:
    """
    Caches checkpoint metadata (keyed by filename + mtime) and trial CSV lists in RAM.
    """

    def __init__(self, experiment_service: ExperimentService) -> None:
        self._exp_service = experiment_service
        self._ckpt_meta_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._trials_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        if not CHECKPOINT_BILSTM_DIR.is_dir():
            return items

        for pt_file in sorted(CHECKPOINT_BILSTM_DIR.glob("*.pt")):
            mtime = pt_file.stat().st_mtime
            cached = self._ckpt_meta_cache.get(pt_file.name)
            if cached is not None and cached[0] == mtime:
                items.append(cached[1])
                continue

            default_model_type = "yolo" if "yolo" in pt_file.name.lower() else "mediapipe"
            default_use_fe = "no_fe" not in pt_file.name.lower()
            info: Dict[str, Any] = {
                "filename": pt_file.name,
                "size_kb": round(pt_file.stat().st_size / 1024.0, 1),
                "model_type": default_model_type,
                "use_fe": default_use_fe,
                "combo_id": combo_key(default_model_type, default_use_fe),
                "is_alias": pt_file.name in _ALIAS_CHECKPOINTS,
                "window_size": WINDOW_SIZE,
                "epoch": None,
                "val_macro_f1": None,
                "val_accuracy": None,
                "val_loss": None,
                "training_hyperparameters": None,
            }
            try:
                ckpt = _safe_torch_load(pt_file, map_location="cpu")
                if isinstance(ckpt, dict):
                    info["model_type"] = str(ckpt.get("model_type", info["model_type"]))
                    info["use_fe"] = bool(ckpt.get("use_fe", info["use_fe"]))
                    info["combo_id"] = combo_key(info["model_type"], info["use_fe"])
                    info["window_size"] = int(ckpt.get("window_size", WINDOW_SIZE))
                    info["epoch"] = ckpt.get("epoch")
                    info["val_macro_f1"] = ckpt.get("val_macro_f1")
                    info["val_accuracy"] = ckpt.get("val_accuracy")
                    info["val_loss"] = ckpt.get("val_loss")
                    info["training_hyperparameters"] = ckpt.get("training_hyperparameters")
            except Exception:
                pass

            self._ckpt_meta_cache[pt_file.name] = (mtime, info)
            items.append(info)
        return items

    def _load_trials_for_model(self, model_type: str) -> List[Dict[str, Any]]:
        meta_csv = KEYPOINTS_DIR / model_type / "metadata_all.csv"
        if not meta_csv.is_file():
            return []

        mtime = meta_csv.stat().st_mtime
        cached = self._trials_cache.get(model_type)
        if cached is not None and cached[0] == mtime:
            return cached[1]

        cols = [
            "trial_key",
            "subject_id",
            "activity_id",
            "activity_name",
            "class_name",
            "split",
            "n_frames",
            "fused_valid_ratio",
            "npy_rel_path",
        ]
        df = pd.read_csv(meta_csv)
        keep_cols = [c for c in cols if c in df.columns]
        records = df[keep_cols].to_dict(orient="records")
        for rec in records:
            rec["trial_key"] = str(rec.get("trial_key", ""))
            rec["subject_id"] = int(rec.get("subject_id", 0))
            rec["activity_id"] = int(rec.get("activity_id", 0))
            rec["activity_name"] = str(rec.get("activity_name", ""))
            rec["class_name"] = str(rec.get("class_name", ""))
            rec["split"] = str(rec.get("split", ""))
            rec["n_frames"] = int(rec.get("n_frames", 0))
            rec["fused_valid_ratio"] = float(rec.get("fused_valid_ratio", 0.0))

        self._trials_cache[model_type] = (mtime, records)
        return records

    def get_summary(self) -> Dict[str, Any]:
        """Lightweight catalog summary (combos + checkpoints) without 1,082 trial rows."""
        bench_map = self._exp_service.get_combo_benchmark_map()
        combos = [
            {k: v for k, v in spec.items() if k != "candidates"}
            | {
                "checkpoint_exists": resolve_checkpoint_path(spec["model_type"], spec["use_fe"]) is not None,
                "benchmark": bench_map.get(spec["combo_id"]),
            }
            for spec in COMBO_SPECS.values()
        ]
        return {
            "combos": combos,
            "recommended_combo_id": "yolo_fe",
            "featured_trial_key": "sub17_act01_trial02",
            "checkpoints": self.list_checkpoints(),
            "classes": CLASSES,
            "has_raw_dataset": DATASET_DIR.is_dir(),
        }

    def get_trials(
        self,
        model_type: str = "yolo",
        split: Optional[str] = None,
        class_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return filtered trial list from RAM cache."""
        trials = self._load_trials_for_model(model_type)
        out = trials
        if split and split != "all":
            out = [t for t in out if t["split"] == split]
        if class_name and class_name != "all":
            out = [t for t in out if t["class_name"] == class_name]
        return out

    def find_trial_record(
        self,
        model_type: str,
        trial_key: Optional[str] = None,
        split: str = "test",
    ) -> Optional[Dict[str, Any]]:
        trials = self._load_trials_for_model(model_type)
        if trial_key:
            for t in trials:
                if t["trial_key"] == trial_key:
                    return t
            return None
        for t in trials:
            if t["split"] == split:
                return t
        return trials[0] if trials else None
