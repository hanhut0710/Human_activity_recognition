"""
app/engine/model_registry.py

Thread-safe in-memory / GPU model cache for BiLSTM checkpoints and Pose backbones
(YOLO11-pose / MediaPipe Pose Landmarker). Models are loaded once and reused
across Start/Stop cycles and Trial switches for < 50ms startup latency.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from config.Config import FEATURE_DIMS, MODELS_DIR, RAW_FEATURE_DIMS, WINDOW_SIZE
from models.BiLSTM.bilstm import HARBiLSTM, build_model, load_checkpoint
from app.services.catalog_service import COMBO_SPECS, combo_key, resolve_checkpoint_path


class ModelRegistry:
    """Caches loaded BiLSTM models and Pose Detectors by configuration key."""

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()
        self._bilstm_cache: Dict[str, Tuple[HARBiLSTM, Dict[str, Any], bool, str]] = {}
        self._yolo_cache: Dict[str, Any] = {}
        self._mp_cache: Dict[str, Any] = {}

    def get_bilstm(
        self,
        model_type: str = "yolo",
        use_fe: bool = True,
        checkpoint_name: Optional[str] = None,
    ) -> Tuple[HARBiLSTM, Dict[str, Any], bool, str]:
        """Return (model, meta, checkpoint_loaded, resolved_ckpt_name) from cache or disk."""
        ckpt_path = resolve_checkpoint_path(
            model_type=model_type,
            use_fe=use_fe,
            checkpoint_name=checkpoint_name,
        )
        cache_key = (
            f"ckpt:{ckpt_path.name}:{ckpt_path.stat().st_mtime}"
            if ckpt_path is not None
            else f"fallback:{model_type}:{use_fe}"
        )

        with self._lock:
            cached = self._bilstm_cache.get(cache_key)
            if cached is not None:
                return cached

        expected_dim = (FEATURE_DIMS if use_fe else RAW_FEATURE_DIMS)[model_type]

        if ckpt_path is not None:
            model, meta = load_checkpoint(ckpt_path, device=self.device)
            meta_out = {
                "model_type": str(meta.get("model_type", model_type)),
                "use_fe": bool(meta.get("use_fe", use_fe)),
                "window_size": int(meta.get("window_size", WINDOW_SIZE)),
                "input_dim": int(meta.get("input_dim", model.input_dim)),
                "epoch": meta.get("epoch"),
                "val_macro_f1": meta.get("val_macro_f1"),
                "val_accuracy": meta.get("val_accuracy"),
                "val_loss": meta.get("val_loss"),
                "training_hyperparameters": meta.get("training_hyperparameters"),
            }
            if meta_out["model_type"] != model_type or meta_out["use_fe"] != use_fe:
                raise ValueError("Checkpoint does not match the selected model_type/use_fe combination.")
            if meta_out["input_dim"] != expected_dim:
                raise ValueError(
                    f"Checkpoint input dimension {meta_out['input_dim']} does not match expected {expected_dim}."
                )
            entry = (model, meta_out, True, ckpt_path.name)
        else:
            model = build_model(model_type=model_type, use_fe=use_fe).to(self.device)
            model.eval()
            expected_name = (
                checkpoint_name
                or COMBO_SPECS.get(combo_key(model_type, use_fe), {}).get(
                    "candidates", [f"best_bilstm_{model_type}_{'fe' if use_fe else 'no_fe'}.pt"]
                )[0]
            )
            meta_out = {
                "model_type": model_type,
                "use_fe": use_fe,
                "window_size": WINDOW_SIZE,
                "input_dim": model.input_dim,
                "epoch": None,
                "val_macro_f1": None,
                "val_accuracy": None,
                "val_loss": None,
                "training_hyperparameters": None,
            }
            entry = (model, meta_out, False, expected_name)

        with self._lock:
            self._bilstm_cache[cache_key] = entry
        return entry

    def get_yolo_pose(self, yolo_weights: str = "yolo11m-pose.pt") -> Tuple[Any, str]:
        """Return cached (yolo_model, yolo_device_str)."""
        yolo_dev = "0" if ("cuda" in str(self.device)) else "cpu"
        cache_key = f"{yolo_weights}:{yolo_dev}"

        with self._lock:
            if cache_key in self._yolo_cache:
                return self._yolo_cache[cache_key], yolo_dev

        from preprocessing.yolo_pose import get_model as get_yolo_model

        weights_path = MODELS_DIR / yolo_weights
        if not weights_path.is_file():
            for fallback in ("yolo11m-pose.pt", "yolo11s-pose.pt", "yolo11n-pose.pt"):
                cand = MODELS_DIR / fallback
                if cand.is_file():
                    weights_path = cand
                    break

        model = get_yolo_model(model_name=weights_path, device=yolo_dev)
        with self._lock:
            self._yolo_cache[cache_key] = model
        return model, yolo_dev

    def get_mediapipe_pose(self, mp_variant: str = "full") -> Tuple[Any, Any]:
        """Return cached (mp_pose_landmarker, mediapipe_module)."""
        import mediapipe as mp

        with self._lock:
            if mp_variant in self._mp_cache:
                return self._mp_cache[mp_variant], mp

        from preprocessing.mediapipe_pose import get_model as get_mp_model

        task_path = MODELS_DIR / f"pose_landmarker_{mp_variant}.task"
        if not task_path.is_file():
            task_path = MODELS_DIR / "pose_landmarker_full.task"

        landmarker = get_mp_model(model_name=task_path)
        with self._lock:
            self._mp_cache[mp_variant] = landmarker
        return landmarker, mp

    def cached_models_summary(self) -> Dict[str, List[str]]:
        with self._lock:
            return {
                "bilstm": list(self._bilstm_cache.keys()),
                "yolo": list(self._yolo_cache.keys()),
                "mediapipe": list(self._mp_cache.keys()),
            }

    def close_all(self) -> None:
        with self._lock:
            for landmarker in self._mp_cache.values():
                try:
                    landmarker.close()
                except Exception:
                    pass
            self._mp_cache.clear()
            self._yolo_cache.clear()
            self._bilstm_cache.clear()
