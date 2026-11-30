"""
app/engine/har_engine.py

Online real-time inference pipeline for Human Activity Recognition & Fall Detection:
Video / Webcam / UP-Fall Trial -> Pose Detection -> Online PersonTracker ->
Skeleton Normalization -> Ring Buffer (36 frames) -> extract_features(use_fe) ->
BiLSTM (+ Temporal Attention) -> EMA Smoothing & Fall Alert -> OpenCV HUD + JPEG Stream.
"""

from __future__ import annotations

import collections
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

# Ensure REPO_ROOT is importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.Config import (
    ACTIVITY_MAP,
    ACTIVITY_NAME_MAP,
    CHECKPOINT_BILSTM_DIR,
    CLASSES,
    CLIP_COORD_VAL,
    DATASET_DIR,
    DEMO_CONFIG,
    FALL_CLASS_IDX,
    FEATURE_DIMS,
    KEYPOINTS_DIR,
    MIN_KP_CONF,
    MODELS_DIR,
    RAW_FEATURE_DIMS,
    TARGET_FPS,
    WINDOW_SIZE,
)
from app.engine.experiment_loader import get_combo_benchmark_map
from models.BiLSTM.bilstm import HARBiLSTM, build_model, load_checkpoint
from preprocessing.feature_engineering import extract_features, rectify_single_camera
from preprocessing.normalize_skeleton import MP_INDICES, YOLO_INDICES, normalize_single_frame
from preprocessing.pose_sequence import PersonTracker, nms_detections


_IMG_EXTS = {".jpg", ".jpeg", ".png"}
_ALIAS_CHECKPOINTS = {"best_bilstm_yolo.pt", "best_bilstm_mediapipe.pt"}


def _safe_torch_load(path: Path, map_location: str = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _get_upfall_frame_paths(trial_dir: Path) -> Tuple[Optional[List[Path]], Optional[List[Path]]]:
    """Return sorted (cam1_paths, cam2_paths) without importing ultralytics."""
    cam1_dir = trial_dir / "Camera1"
    cam2_dir = trial_dir / "Camera2"
    cam1 = sorted([p for p in cam1_dir.iterdir() if p.suffix.lower() in _IMG_EXTS]) if cam1_dir.is_dir() else []
    cam2 = sorted([p for p in cam2_dir.iterdir() if p.suffix.lower() in _IMG_EXTS]) if cam2_dir.is_dir() else []
    if not cam1 or not cam2:
        return None, None
    return cam1, cam2


def _is_pose_valid(kp: np.ndarray, model_type: str = "yolo", frame_size: Optional[Tuple[int, int]] = None) -> bool:
    """Validate single-frame pixel-space keypoints without importing ultralytics."""
    if kp is None or kp.ndim != 2 or kp.shape[1] < 2:
        return False

    xy = kp[:, :2]
    conf = kp[:, 2] if kp.shape[1] >= 3 else np.ones(len(kp), dtype=np.float32)

    if np.isnan(xy).any() or not np.isfinite(xy).all():
        return False
    if float(np.abs(xy).sum()) <= 1e-4:
        return False

    min_conf_thresh = 0.20
    good_kps = conf >= min_conf_thresh
    min_required_kps = 5 if model_type == "yolo" else 8
    if int(np.sum(good_kps)) < min_required_kps:
        return False

    pts = xy[good_kps]
    x_min, y_min = np.min(pts, axis=0)
    x_max, y_max = np.max(pts, axis=0)
    span = max(float(x_max - x_min), float(y_max - y_min))

    ref_size = float(min(frame_size)) if frame_size is not None else 224.0
    if span < ref_size * 0.08:
        return False

    if model_type == "yolo" and len(kp) >= 13:
        sh_valid = conf[5] >= min_conf_thresh or conf[6] >= min_conf_thresh
        hip_valid = conf[11] >= min_conf_thresh or conf[12] >= min_conf_thresh
        if sh_valid and hip_valid:
            sh_pt = xy[5] if conf[5] >= conf[6] else xy[6]
            hip_pt = xy[11] if conf[11] >= conf[12] else xy[12]
            if float(np.linalg.norm(sh_pt - hip_pt)) < ref_size * 0.03:
                return False
    elif model_type == "mediapipe" and len(kp) >= 25:
        sh_valid = conf[11] >= min_conf_thresh or conf[12] >= min_conf_thresh
        hip_valid = conf[23] >= min_conf_thresh or conf[24] >= min_conf_thresh
        if sh_valid and hip_valid:
            sh_pt = xy[11] if conf[11] >= conf[12] else xy[12]
            hip_pt = xy[23] if conf[23] >= conf[24] else xy[24]
            if float(np.linalg.norm(sh_pt - hip_pt)) < ref_size * 0.03:
                return False

    return True


# ==================== EXPERIMENT COMBO SPECS ====================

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


# ==================== SKELETON EDGES (BGR FOR OPENCV) ====================

# Colors converted from RGB in utils/visualize_trial.py to BGR for OpenCV
YOLO_SKELETON_EDGES: List[Tuple[int, int, Tuple[int, int, int]]] = [
    (0, 1, (255, 0, 255)),
    (0, 2, (255, 0, 170)),
    (1, 3, (85, 0, 255)),
    (2, 4, (170, 0, 255)),
    (5, 6, (0, 85, 255)),
    (5, 7, (0, 170, 255)),
    (6, 8, (0, 255, 255)),
    (7, 9, (0, 255, 170)),
    (8, 10, (0, 255, 85)),
    (5, 11, (0, 0, 255)),
    (6, 12, (85, 0, 255)),
    (11, 12, (170, 0, 255)),
    (11, 13, (255, 0, 255)),
    (12, 14, (255, 0, 170)),
    (13, 15, (85, 0, 255)),
    (14, 16, (170, 0, 255)),
]

MP_SKELETON_EDGES: List[Tuple[int, int, Tuple[int, int, int]]] = [
    (0, 1, (200, 200, 200)),
    (1, 2, (200, 200, 200)),
    (2, 3, (200, 200, 200)),
    (3, 7, (200, 200, 200)),
    (0, 4, (150, 150, 150)),
    (4, 5, (150, 150, 150)),
    (5, 6, (150, 150, 150)),
    (6, 8, (150, 150, 150)),
    (9, 10, (200, 200, 200)),
    (11, 12, (0, 85, 255)),
    (11, 13, (0, 170, 255)),
    (13, 15, (0, 255, 255)),
    (12, 14, (0, 255, 170)),
    (14, 16, (0, 255, 85)),
    (11, 23, (0, 0, 255)),
    (12, 24, (85, 0, 255)),
    (23, 24, (170, 0, 255)),
    (23, 25, (255, 0, 255)),
    (25, 27, (85, 0, 255)),
    (27, 29, (255, 0, 170)),
    (27, 31, (255, 0, 170)),
    (24, 26, (170, 0, 255)),
    (26, 28, (170, 0, 255)),
    (28, 30, (170, 0, 170)),
    (28, 32, (170, 0, 170)),
    (15, 17, (0, 200, 200)),
    (15, 19, (0, 200, 200)),
    (15, 21, (0, 200, 200)),
    (16, 18, (0, 200, 100)),
    (16, 20, (0, 200, 100)),
    (16, 22, (0, 200, 100)),
]

CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "fall": (48, 48, 255),
    "walking": (255, 180, 60),
    "standing": (90, 210, 90),
    "sitting": (220, 180, 70),
    "picking_up": (0, 190, 255),
    "jumping": (255, 110, 220),
    "lying": (170, 170, 170),
}


# ==================== DATA CLASSES & HELPERS ====================

@dataclass
class EngineConfig:
    """Configuration for starting a HAREngine inference session."""

    source_type: str = "upfall_trial"          # 'webcam' | 'file' | 'upfall_trial'
    model_type: str = "yolo"                   # 'yolo' | 'mediapipe'
    use_fe: bool = True                        # True | False
    checkpoint_name: Optional[str] = None      # e.g. 'best_bilstm_yolo_fe.pt'
    webcam_id: int = 0
    video_path: Optional[str] = None
    trial_key: Optional[str] = None            # e.g. 'sub16_act01_trial01'
    split: str = "test"                        # 'train' | 'valid' | 'test'
    fall_threshold: float = float(DEMO_CONFIG["fall_threshold"])
    infer_stride: int = int(DEMO_CONFIG["infer_stride"])
    ema_alpha: float = float(DEMO_CONFIG["ema_alpha"])
    alert_hold_sec: float = float(DEMO_CONFIG["alert_hold_sec"])
    target_fps: float = 22.0                   # Playback pacing for file / trial (>= 20 FPS)
    loop: bool = True
    yolo_weights: str = "yolo11m-pose.pt"      # yolo11m-pose.pt | yolo11s-pose.pt | yolo11n-pose.pt
    mp_variant: str = "full"                   # lite | full | heavy
    rot_tta: bool = False                      # Optional TTA fallback on live camera


def _combo_key(model_type: str, use_fe: bool) -> str:
    return f"{model_type}_{'fe' if use_fe else 'no_fe'}"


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

    spec = COMBO_SPECS.get(_combo_key(model_type, use_fe))
    if spec:
        for fname in spec["candidates"]:
            path = CHECKPOINT_BILSTM_DIR / fname
            if path.is_file():
                return path
    return None


def load_bilstm_model(
    model_type: str = "yolo",
    use_fe: bool = True,
    checkpoint_name: Optional[str] = None,
    device: str = "cpu",
) -> Tuple[HARBiLSTM, Dict[str, Any], bool, str]:
    """
    Load a trained BiLSTM checkpoint if present; otherwise fall back safely
    to an initialized HARBiLSTM architecture for the requested (model_type, use_fe).

    Returns:
        (model, meta, checkpoint_loaded, resolved_ckpt_name)
    """
    ckpt_path = resolve_checkpoint_path(
        model_type=model_type,
        use_fe=use_fe,
        checkpoint_name=checkpoint_name,
    )
    if ckpt_path is not None:
        model, meta = load_checkpoint(ckpt_path, device=device)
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
        expected_dim = (FEATURE_DIMS if use_fe else RAW_FEATURE_DIMS)[model_type]
        if meta_out["model_type"] != model_type or meta_out["use_fe"] != use_fe:
            raise ValueError("Checkpoint does not match the selected model_type/use_fe combination.")
        if meta_out["input_dim"] != expected_dim:
            raise ValueError(
                f"Checkpoint input dimension {meta_out['input_dim']} does not match expected {expected_dim}."
            )
        return model, meta_out, True, ckpt_path.name

    model = build_model(model_type=model_type, use_fe=use_fe).to(device)
    model.eval()
    expected_name = (
        checkpoint_name
        or COMBO_SPECS.get(_combo_key(model_type, use_fe), {}).get(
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
    return model, meta_out, False, expected_name


def list_checkpoints() -> List[Dict[str, Any]]:
    """Return all .pt checkpoint files available inside CHECKPOINT_BILSTM_DIR."""
    items: List[Dict[str, Any]] = []
    if not CHECKPOINT_BILSTM_DIR.is_dir():
        return items

    for pt_file in sorted(CHECKPOINT_BILSTM_DIR.glob("*.pt")):
        default_model_type = "yolo" if "yolo" in pt_file.name.lower() else "mediapipe"
        default_use_fe = "no_fe" not in pt_file.name.lower()
        info: Dict[str, Any] = {
            "filename": pt_file.name,
            "size_kb": round(pt_file.stat().st_size / 1024.0, 1),
            "model_type": default_model_type,
            "use_fe": default_use_fe,
            "combo_id": _combo_key(default_model_type, default_use_fe),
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
                info["combo_id"] = _combo_key(info["model_type"], info["use_fe"])
                info["window_size"] = int(ckpt.get("window_size", WINDOW_SIZE))
                info["epoch"] = ckpt.get("epoch")
                info["val_macro_f1"] = ckpt.get("val_macro_f1")
                info["val_accuracy"] = ckpt.get("val_accuracy")
                info["val_loss"] = ckpt.get("val_loss")
                info["training_hyperparameters"] = ckpt.get("training_hyperparameters")
        except Exception:
            pass
        items.append(info)
    return items


def _check_trial_has_raw_images(trial_key: str) -> Optional[Path]:
    """Check whether raw Camera1/Camera2 images exist in UP_fall_dataset for a trial_key."""
    try:
        parts = trial_key.split("_")
        sub_id = int(parts[0].replace("sub", ""))
        act_id = int(parts[1].replace("act", ""))
        trial_id = int(parts[2].replace("trial", ""))
    except (IndexError, ValueError):
        return None

    trial_dir = DATASET_DIR / f"Subject{sub_id}" / f"Activity{act_id}" / f"Trial{trial_id}"
    cam1, cam2 = _get_upfall_frame_paths(trial_dir)
    if cam1 and cam2:
        return trial_dir
    return None


def get_available_catalog() -> Dict[str, Any]:
    """Discover available checkpoints, combo presets, benchmark metrics, and UP-Fall trials on disk."""
    trials_by_model: Dict[str, List[Dict[str, Any]]] = {"yolo": [], "mediapipe": []}
    for m_type in ("yolo", "mediapipe"):
        meta_csv = KEYPOINTS_DIR / m_type / "metadata_all.csv"
        if not meta_csv.is_file():
            continue
        df = pd.read_csv(meta_csv)
        for _, row in df.iterrows():
            trials_by_model[m_type].append(
                {
                    "trial_key": str(row["trial_key"]),
                    "subject_id": int(row["subject_id"]),
                    "activity_id": int(row["activity_id"]),
                    "activity_name": str(row["activity_name"]),
                    "class_name": str(row["class_name"]),
                    "split": str(row["split"]),
                    "n_frames": int(row["n_frames"]),
                    "fused_valid_ratio": float(row.get("fused_valid_ratio", 0.0)),
                }
            )

    bench_map = get_combo_benchmark_map()
    return {
        "combos": [
            {k: v for k, v in spec.items() if k != "candidates"}
            | {
                "checkpoint_exists": resolve_checkpoint_path(spec["model_type"], spec["use_fe"]) is not None,
                "benchmark": bench_map.get(spec["combo_id"]),
            }
            for spec in COMBO_SPECS.values()
        ],
        "recommended_combo_id": "yolo_fe",
        "featured_trial_key": "sub17_act01_trial02",
        "checkpoints": list_checkpoints(),
        "trials": trials_by_model,
        "classes": CLASSES,
        "has_raw_dataset": DATASET_DIR.is_dir(),
    }


def fuse_pose_frame(
    cam1_norm: np.ndarray,
    cam2_norm: Optional[np.ndarray] = None,
    model_type: str = "yolo",
) -> np.ndarray:
    """
    Fuse normalized single-frame skeletons from Camera 1 and Camera 2.
    For single-camera inputs (webcam / file), Camera 2 is zero-padded.
    """
    n_kp = 17 if model_type == "yolo" else 33
    c1 = np.asarray(cam1_norm, dtype=np.float32).reshape(n_kp, 3)
    if cam2_norm is None:
        c2 = np.zeros((n_kp, 3), dtype=np.float32)
    else:
        c2 = np.asarray(cam2_norm, dtype=np.float32).reshape(n_kp, 3)
    return np.concatenate([c1, c2], axis=0).astype(np.float32)


# ==================== ONLINE POSE & TRACKING ====================

class OnlineCameraProcessor:
    """
    Single-frame pose detection -> PersonTracker -> pose validity check ->
    skeleton normalization for real-time camera or video streams.
    """

    def __init__(
        self,
        model_type: str = "yolo",
        device: str = "cpu",
        yolo_weights: str = "yolo11m-pose.pt",
        mp_variant: str = "full",
        rot_tta: bool = False,
    ):
        self.model_type = model_type
        self.device = device
        self.yolo_weights = yolo_weights
        self.mp_variant = mp_variant
        self.rot_tta = rot_tta

        self.n_kp = 17 if model_type == "yolo" else 33
        self._norm_indices = YOLO_INDICES if model_type == "yolo" else MP_INDICES
        self.tracker = PersonTracker(iou_thresh=0.3, centroid_thresh=0.25, max_misses=30, min_hits=1)
        self.target_track_id: Optional[int] = None
        self.last_valid_centroid: Optional[np.ndarray] = None

        self.pose_model = None
        self._mp_module = None
        self._normalize_fn = None
        self._init_detector()

    def _init_detector(self) -> None:
        if self.model_type == "yolo":
            from preprocessing.yolo_pose import get_model as get_yolo_model, normalize_yolo

            weights_path = MODELS_DIR / self.yolo_weights
            if not weights_path.is_file():
                for fallback in ("yolo11m-pose.pt", "yolo11s-pose.pt", "yolo11n-pose.pt"):
                    cand = MODELS_DIR / fallback
                    if cand.is_file():
                        weights_path = cand
                        break
            yolo_dev = "0" if ("cuda" in str(self.device)) else "cpu"
            self.yolo_dev = yolo_dev
            self.pose_model = get_yolo_model(model_name=weights_path, device=yolo_dev)
            self._normalize_fn = normalize_yolo
        elif self.model_type == "mediapipe":
            import mediapipe as mp
            from preprocessing.mediapipe_pose import get_model as get_mp_model, normalize_mediapipe

            task_path = MODELS_DIR / f"pose_landmarker_{self.mp_variant}.task"
            if not task_path.is_file():
                task_path = MODELS_DIR / "pose_landmarker_full.task"
            self._mp_module = mp
            self.pose_model = get_mp_model(model_name=task_path)
            self._normalize_fn = normalize_mediapipe
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

    def close(self) -> None:
        if self.model_type == "mediapipe" and self.pose_model is not None:
            try:
                self.pose_model.close()
            except Exception:
                pass
            self.pose_model = None

    def reset_tracker(self) -> None:
        self.tracker.reset()
        self.target_track_id = None
        self.last_valid_centroid = None

    def _detect_yolo(self, frame_bgr: np.ndarray, conf: float = 0.20) -> List[Dict[str, Any]]:
        H, W = frame_bgr.shape[:2]
        dets = self._run_yolo_single(frame_bgr, W=W, H=H, conf=conf, rot_mode=0)
        if self.rot_tta and not dets:
            for rot_mode, rot_code in ((1, cv2.ROTATE_90_CLOCKWISE), (2, cv2.ROTATE_90_COUNTERCLOCKWISE)):
                rot_img = cv2.rotate(frame_bgr, rot_code)
                rot_dets = self._run_yolo_single(rot_img, W=W, H=H, conf=0.10, rot_mode=rot_mode)
                if rot_dets:
                    dets = rot_dets
                    break
        if len(dets) > 1:
            dets = nms_detections(dets, iou_thresh=0.30, ios_thresh=0.65, dist_thresh=25.0)
        return dets

    def _run_yolo_single(
        self,
        img_bgr: np.ndarray,
        W: int,
        H: int,
        conf: float,
        rot_mode: int,
    ) -> List[Dict[str, Any]]:
        frame_dets: List[Dict[str, Any]] = []
        with torch.no_grad():
            results = self.pose_model.predict(
                img_bgr,
                imgsz=640,
                conf=conf,
                verbose=False,
                device=self.yolo_dev,
            )
        if not results:
            return frame_dets

        r = results[0]
        if r.keypoints is None or len(r.keypoints) == 0 or r.boxes is None or r.boxes.conf is None:
            return frame_dets

        confs = r.boxes.conf.cpu().numpy() if hasattr(r.boxes.conf, "cpu") else np.asarray(r.boxes.conf)
        n_det = min(len(r.keypoints), len(confs))
        for i in range(n_det):
            kp_data = r.keypoints[i].data
            kp_arr = kp_data.cpu().numpy() if hasattr(kp_data, "cpu") else np.asarray(kp_data)
            if kp_arr.ndim == 3:
                kp_arr = kp_arr[0]
            if kp_arr.shape != (17, 3):
                continue

            kp_orig = kp_arr.copy()
            if rot_mode == 1:
                kp_orig[:, 0] = kp_arr[:, 1]
                kp_orig[:, 1] = float(H - 1) - kp_arr[:, 0]
            elif rot_mode == 2:
                kp_orig[:, 0] = float(W - 1) - kp_arr[:, 1]
                kp_orig[:, 1] = kp_arr[:, 0]

            valid = kp_orig[:, 2] >= 0.10
            if int(np.sum(valid)) < 3:
                continue

            x1 = float(np.clip(np.min(kp_orig[valid, 0]), 0.0, W))
            y1 = float(np.clip(np.min(kp_orig[valid, 1]), 0.0, H))
            x2 = float(np.clip(np.max(kp_orig[valid, 0]), 0.0, W))
            y2 = float(np.clip(np.max(kp_orig[valid, 1]), 0.0, H))
            if max(x2 - x1, y2 - y1) < float(min(H, W)) * 0.05:
                continue

            frame_dets.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "centroid": np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32),
                    "keypoints": kp_orig.astype(np.float32),
                    "score": float(confs[i]) * (1.0 if rot_mode == 0 else 0.85),
                }
            )
        return frame_dets

    def _detect_mediapipe(self, frame_bgr: np.ndarray, conf: float = 0.15) -> List[Dict[str, Any]]:
        H, W = frame_bgr.shape[:2]
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = self._mp_module.Image(
            image_format=self._mp_module.ImageFormat.SRGB,
            data=np.ascontiguousarray(img_rgb),
        )
        result = self.pose_model.detect(mp_img)
        pose_landmarks = getattr(result, "pose_landmarks", None) or []

        dets: List[Dict[str, Any]] = []
        for pose in pose_landmarks:
            if not pose:
                continue
            kp = np.zeros((33, 3), dtype=np.float32)
            vis_vals: List[float] = []
            for i, lm in enumerate(pose[:33]):
                kp[i, 0] = float(lm.x) * W
                kp[i, 1] = float(lm.y) * H
                vis = float(getattr(lm, "visibility", 0.0) or 0.0)
                kp[i, 2] = vis
                vis_vals.append(vis)

            raw_score = float(np.mean(vis_vals)) if vis_vals else 0.0
            if raw_score < conf:
                continue

            pts = kp[kp[:, 2] >= 0.10, :2]
            if pts.size == 0:
                pts = kp[:, :2]
            x1 = float(np.clip(np.min(pts[:, 0]), 0.0, W))
            y1 = float(np.clip(np.min(pts[:, 1]), 0.0, H))
            x2 = float(np.clip(np.max(pts[:, 0]), 0.0, W))
            y2 = float(np.clip(np.max(pts[:, 1]), 0.0, H))
            if max(x2 - x1, y2 - y1) < float(min(H, W)) * 0.05:
                continue

            dets.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "centroid": np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32),
                    "keypoints": kp,
                    "score": raw_score,
                }
            )
        if len(dets) > 1:
            dets = nms_detections(dets, iou_thresh=0.25, ios_thresh=0.60, dist_thresh=25.0)
        return dets

    def process_frame(
        self, frame_bgr: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[Tuple[float, float, float, float]]]:
        """
        Detect, track, validate, and normalize skeleton for one BGR frame.

        Returns:
            kp_norm: (n_kp, 3) normalized keypoints (zeros if invalid/missing)
            kp_pixel: (n_kp, 3) pixel-space keypoints for rendering, or None
            bbox: (x1, y1, x2, y2) tracked person bbox, or None
        """
        H, W = frame_bgr.shape[:2]
        frame_size = (W, H)
        diag = float(np.hypot(W, H))

        dets = self._detect_yolo(frame_bgr) if self.model_type == "yolo" else self._detect_mediapipe(frame_bgr)
        self.tracker.update(dets, frame_size=frame_size)

        if self.target_track_id is None:
            main = self.tracker.select_main_track(frame_size=frame_size)
            if main is not None:
                self.target_track_id = main.id

        target = next((tr for tr in self.tracker.tracks if tr.id == self.target_track_id), None)

        if (target is None or not target.matched_this_frame) and self.last_valid_centroid is not None:
            active = [tr for tr in self.tracker.tracks if tr.matched_this_frame]
            candidates = []
            max_relink_dist = 0.25 * diag
            for tr in active:
                if not self.tracker.can_relink(self.target_track_id, tr.id):
                    continue
                dist = float(np.linalg.norm(tr.centroid - self.last_valid_centroid))
                if dist <= max_relink_dist:
                    candidates.append((dist, tr))
            if candidates:
                candidates.sort(key=lambda item: item[0])
                target = candidates[0][1]
                self.target_track_id = target.id

        if target is None or not target.matched_this_frame:
            return np.zeros((self.n_kp, 3), dtype=np.float32), None, None

        kp_raw = np.asarray(target.keypoints, dtype=np.float32)
        candidate = np.zeros((self.n_kp, 3), dtype=np.float32)
        n = min(self.n_kp, kp_raw.shape[0])
        c = min(3, kp_raw.shape[1])
        candidate[:n, :c] = kp_raw[:n, :c]

        if not _is_pose_valid(candidate, model_type=self.model_type, frame_size=frame_size):
            return np.zeros((self.n_kp, 3), dtype=np.float32), None, None

        self.last_valid_centroid = target.centroid.copy()
        kp_norm = normalize_single_frame(
            candidate,
            self._norm_indices["left_hip"],
            self._norm_indices["right_hip"],
            self._norm_indices["left_shoulder"],
            self._norm_indices["right_shoulder"],
        )
        bbox = tuple(float(v) for v in target.bbox)
        return kp_norm.astype(np.float32), candidate, bbox


# ==================== OPENCV RENDERING & HUD ====================

def draw_skeleton_on_frame(
    frame_bgr: np.ndarray,
    kp_pixel: Optional[np.ndarray],
    model_type: str = "yolo",
    bbox: Optional[Tuple[float, float, float, float]] = None,
    conf_thresh: float = MIN_KP_CONF,
) -> np.ndarray:
    """Draw skeleton edges, joints, and tracked bounding box directly on a BGR image."""
    if bbox is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (255, 200, 40), 2)

    if kp_pixel is None:
        return frame_bgr

    edges = YOLO_SKELETON_EDGES if model_type == "yolo" else MP_SKELETON_EDGES
    for a, b, color_bgr in edges:
        if a < len(kp_pixel) and b < len(kp_pixel):
            if kp_pixel[a, 2] >= conf_thresh and kp_pixel[b, 2] >= conf_thresh:
                pt1 = (int(round(kp_pixel[a, 0])), int(round(kp_pixel[a, 1])))
                pt2 = (int(round(kp_pixel[b, 0])), int(round(kp_pixel[b, 1])))
                cv2.line(frame_bgr, pt1, pt2, color_bgr, 2, lineType=cv2.LINE_AA)

    for i in range(len(kp_pixel)):
        conf = float(kp_pixel[i, 2])
        if conf >= conf_thresh:
            pt = (int(round(kp_pixel[i, 0])), int(round(kp_pixel[i, 1])))
            joint_color = (60, 240, 60) if conf >= 0.6 else (0, 220, 255)
            cv2.circle(frame_bgr, pt, 4, joint_color, -1, lineType=cv2.LINE_AA)
            cv2.circle(frame_bgr, pt, 4, (20, 20, 20), 1, lineType=cv2.LINE_AA)

    return frame_bgr


def render_normalized_camera_view(
    kp_norm: np.ndarray,
    model_type: str = "yolo",
    cam_label: str = "Camera 1",
    width: int = 480,
    height: int = 360,
) -> np.ndarray:
    """
    Render a clean 2D viewport for pre-extracted normalized keypoints
    when raw UP-Fall images are not present on disk.
    Uses rectify_single_camera purely for scale-safe visual projection.
    """
    canvas = np.full((height, width, 3), (24, 28, 36), dtype=np.uint8)

    # Subtle background grid
    for gx in range(0, width, 40):
        cv2.line(canvas, (gx, 0), (gx, height), (36, 41, 52), 1)
    for gy in range(0, height, 40):
        cv2.line(canvas, (0, gy), (width, gy), (36, 41, 52), 1)

    # Reference axes & floor guide
    cx, cy = width // 2, int(height * 0.48)
    cv2.line(canvas, (cx, 36), (cx, height - 18), (50, 58, 72), 1)
    cv2.line(canvas, (20, cy), (width - 20, cy), (50, 58, 72), 1)

    cv2.putText(
        canvas,
        cam_label,
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (215, 225, 240),
        2,
        cv2.LINE_AA,
    )

    if float(np.abs(kp_norm[:, :2]).sum()) <= 1e-4:
        cv2.putText(
            canvas,
            "NO POSE / CAMERA DROPPED",
            (width // 2 - 135, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (110, 120, 145),
            2,
            cv2.LINE_AA,
        )
        return canvas

    # Rectify scale for display so side-view scale explosions remain readable
    rect = rectify_single_camera(
        kp_norm[None, :, :],
        model_type=model_type,
        min_conf=MIN_KP_CONF,
        clip_val=CLIP_COORD_VAL,
    )[0]

    scale_px = min(width, height) * 0.19
    kp_px = rect.copy()
    kp_px[:, 0] = cx + rect[:, 0] * scale_px
    kp_px[:, 1] = cy + rect[:, 1] * scale_px

    draw_skeleton_on_frame(canvas, kp_px, model_type=model_type, bbox=None, conf_thresh=MIN_KP_CONF)
    return canvas


def draw_hud_overlay(frame_bgr: np.ndarray, snapshot: Dict[str, Any]) -> np.ndarray:
    """Overlay real-time status bar, predicted action, FPS, and flashing fall banner."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    # Top translucent status bar
    bar_h = 58
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (16, 20, 28), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

    pred_cls = snapshot["predicted_class"]
    pred_prob = snapshot["predicted_prob"] * 100.0
    fall_prob = snapshot["fall_prob"] * 100.0
    fps = snapshot["fps"]
    buf_sz = snapshot["buffer_size"]
    win_sz = snapshot["window_size"]
    fe_tag = "FE" if snapshot["use_fe"] else "No-FE"
    model_tag = f"{snapshot['model_type'].upper()} + {fe_tag} ({snapshot['feature_dim']}d)"

    cls_color = CLASS_COLORS_BGR.get(pred_cls, (220, 220, 220))
    cv2.putText(
        out,
        f"PRED: {pred_cls.upper()} ({pred_prob:.1f}%)",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        cls_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"Model: {model_tag}  |  Buffer: {buf_sz}/{win_sz}  |  Fall: {fall_prob:.1f}%",
        (14, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (210, 220, 235),
        1,
        cv2.LINE_AA,
    )

    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(
        out,
        fps_text,
        (w - 135, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (110, 245, 140) if fps >= 20.0 else (0, 200, 255),
        2,
        cv2.LINE_AA,
    )

    if snapshot.get("ground_truth_class"):
        gt_text = f"GT: {snapshot['ground_truth_class']}"
        cv2.putText(
            out,
            gt_text,
            (w - 135, 49),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 200, 225),
            1,
            cv2.LINE_AA,
        )

    if snapshot.get("is_fall_alert"):
        # Flashing red border & warning banner
        flash_on = int(time.time() * 4) % 2 == 0
        border_color = (30, 30, 255) if flash_on else (0, 120, 255)
        cv2.rectangle(out, (2, 2), (w - 3, h - 3), border_color, 6)
        banner_w = min(440, w - 40)
        bx1 = (w - banner_w) // 2
        by1 = bar_h + 10
        cv2.rectangle(out, (bx1, by1), (bx1 + banner_w, by1 + 42), (25, 25, 225), -1)
        cv2.rectangle(out, (bx1, by1), (bx1 + banner_w, by1 + 42), (255, 255, 255), 2)
        cv2.putText(
            out,
            f"ALERT: FALL DETECTED! ({fall_prob:.1f}%)",
            (bx1 + 22, by1 + 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return out


def make_standby_jpeg(
    title: str = "HAR & FALL DETECTION ENGINE",
    subtitle: str = "Select a source and press Start in the Streamlit dashboard",
    is_error: bool = False,
) -> bytes:
    """Create a valid JPEG placeholder image when stream is idle or errored."""
    w, h = 960, 420
    img = np.full((h, w, 3), (20, 24, 32), dtype=np.uint8)
    accent = (55, 65, 240) if is_error else (235, 165, 65)
    cv2.rectangle(img, (16, 16), (w - 16, h - 16), accent, 2)
    cv2.putText(
        img,
        title,
        (48, h // 2 - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (240, 245, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        subtitle[:90],
        (48, h // 2 + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (180, 195, 215),
        1,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""


# ==================== MAIN REAL-TIME ENGINE ====================

class HAREngine:
    """
    Thread-safe Real-time Human Activity Recognition & Fall Detection Engine.
    Runs background video ingestion, pose estimation, tracking, feature engineering,
    BiLSTM sequence classification, and JPEG frame encoding for FastAPI MJPEG streaming.
    """

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._model: Optional[HARBiLSTM] = None
        self._config = EngineConfig()
        self._checkpoint_loaded = False
        self._checkpoint_name = ""
        self._checkpoint_meta: Dict[str, Any] = {}
        self._feature_dim = FEATURE_DIMS["yolo"]
        self._window_size = WINDOW_SIZE

        self._pose_buffer: Deque[np.ndarray] = collections.deque(maxlen=WINDOW_SIZE)
        self._ema_probs = np.zeros(len(CLASSES), dtype=np.float32)
        self._raw_probs = np.zeros(len(CLASSES), dtype=np.float32)
        self._attn_weights = np.zeros(WINDOW_SIZE, dtype=np.float32)

        self._is_running = False
        self._frame_idx = 0
        self._total_frames = 0
        self._fps = 0.0
        self._source_label = "Idle"
        self._ground_truth_class: Optional[str] = None
        self._last_fall_alert_ts = 0.0
        self._last_fall_log_ts = 0.0
        self._fall_logs: List[Dict[str, Any]] = []
        self._last_error: Optional[str] = None

        self._latest_jpeg: bytes = make_standby_jpeg()

    # -- public lifecycle API -----------------------------------------------

    def start(self, config: EngineConfig) -> Dict[str, Any]:
        """Stop any running stream, load the model/checkpoint, and start inference thread."""
        self.stop()

        model, meta, ckpt_loaded, ckpt_name = load_bilstm_model(
            model_type=config.model_type,
            use_fe=config.use_fe,
            checkpoint_name=config.checkpoint_name,
            device=self.device,
        )

        # Checkpoint metadata overrides config so feature dimensions always stay aligned
        if meta["model_type"] != config.model_type or bool(meta["use_fe"]) != config.use_fe:
            raise ValueError(
                "Selected checkpoint does not match the chosen model_type/use_fe combination."
            )
        expected_dim = (FEATURE_DIMS if config.use_fe else RAW_FEATURE_DIMS)[config.model_type]
        if int(meta["input_dim"]) != expected_dim:
            raise ValueError(
                f"Checkpoint input dimension {meta['input_dim']} does not match expected {expected_dim}."
            )
        resolved_cfg = EngineConfig(**asdict(config))
        window_size = int(meta["window_size"])
        if window_size <= 0:
            raise ValueError("Checkpoint window_size must be positive.")

        bench_map = get_combo_benchmark_map()
        combo_bench = bench_map.get(_combo_key(resolved_cfg.model_type, resolved_cfg.use_fe)) or {}
        ckpt_meta = {
            "epoch": meta.get("epoch"),
            "val_macro_f1": meta.get("val_macro_f1"),
            "val_accuracy": meta.get("val_accuracy"),
            "val_loss": meta.get("val_loss"),
            "training_hyperparameters": meta.get("training_hyperparameters"),
            "test_accuracy_pct": combo_bench.get("overall_accuracy_pct"),
            "test_macro_f1_pct": combo_bench.get("macro_f1_pct"),
            "test_fall_f1_pct": combo_bench.get("fall_f1_pct"),
            "num_params": combo_bench.get("num_params"),
        }

        with self._lock:
            self._model = model
            self._config = resolved_cfg
            self._checkpoint_loaded = ckpt_loaded
            self._checkpoint_name = ckpt_name
            self._checkpoint_meta = ckpt_meta
            self._feature_dim = int(meta["input_dim"])
            self._window_size = window_size
            self._pose_buffer = collections.deque(maxlen=window_size)
            self._ema_probs = np.zeros(len(CLASSES), dtype=np.float32)
            self._raw_probs = np.zeros(len(CLASSES), dtype=np.float32)
            self._attn_weights = np.zeros(window_size, dtype=np.float32)
            self._frame_idx = 0
            self._total_frames = 0
            self._fps = 0.0
            self._ground_truth_class = None
            self._last_fall_alert_ts = 0.0
            self._last_fall_log_ts = 0.0
            self._last_error = None
            self._source_label = self._format_source_label(resolved_cfg)
            self._is_running = True
            self._latest_jpeg = make_standby_jpeg(
                title="INITIALIZING PIPELINE...",
                subtitle=f"{resolved_cfg.model_type.upper()} | FE={resolved_cfg.use_fe} | {self._source_label}",
            )

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="HAREngineThread", daemon=True)
        self._thread.start()
        return self.get_telemetry()

    def stop(self) -> Dict[str, Any]:
        """Signal background worker to stop and wait briefly for clean shutdown."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=30.0)
        self._thread = None
        with self._lock:
            self._is_running = False
            if self._last_error is None:
                self._latest_jpeg = make_standby_jpeg(
                    title="STREAM STOPPED",
                    subtitle="Ready. Select configuration and press Start.",
                )
        return self.get_telemetry()

    def clear_logs(self) -> None:
        with self._lock:
            self._fall_logs.clear()

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_jpeg

    def get_telemetry(self) -> Dict[str, Any]:
        """Return lightweight JSON-serializable snapshot for FastAPI /api/telemetry."""
        with self._lock:
            probs = self._ema_probs.copy()
            total_p = float(probs.sum())
            if total_p <= 1e-6:
                probs_dict = {cls_name: 0.0 for cls_name in CLASSES}
                pred_cls = "waiting_buffer"
                pred_prob = 0.0
                fall_prob = 0.0
            else:
                probs_norm = probs / total_p
                probs_dict = {cls_name: round(float(probs_norm[i]), 4) for i, cls_name in enumerate(CLASSES)}
                best_idx = int(np.argmax(probs_norm))
                pred_cls = CLASSES[best_idx]
                pred_prob = round(float(probs_norm[best_idx]), 4)
                fall_prob = round(float(probs_norm[FALL_CLASS_IDX]), 4)

            now = time.time()
            is_alert = (now - self._last_fall_alert_ts) <= self._config.alert_hold_sec
            return {
                "is_running": self._is_running,
                "device": self.device,
                "fps": round(float(self._fps), 2),
                "frame_idx": int(self._frame_idx),
                "total_frames": int(self._total_frames),
                "buffer_size": len(self._pose_buffer),
                "window_size": int(self._window_size),
                "model_type": self._config.model_type,
                "use_fe": bool(self._config.use_fe),
                "feature_dim": int(self._feature_dim),
                "checkpoint_name": self._checkpoint_name,
                "checkpoint_loaded": self._checkpoint_loaded,
                "checkpoint_meta": dict(self._checkpoint_meta),
                "source_type": self._config.source_type,
                "source_label": self._source_label,
                "ground_truth_class": self._ground_truth_class,
                "probs": probs_dict,
                "probs_list": [probs_dict[c] for c in CLASSES],
                "predicted_class": pred_cls,
                "predicted_prob": pred_prob,
                "fall_prob": fall_prob,
                "fall_threshold": round(float(self._config.fall_threshold), 3),
                "is_fall_alert": bool(is_alert),
                "attn_weights": [round(float(w), 4) for w in self._attn_weights.tolist()],
                "fall_logs": list(self._fall_logs),
                "last_error": self._last_error,
            }

    # -- internal inference & buffering -------------------------------------

    @staticmethod
    def _format_source_label(cfg: EngineConfig) -> str:
        if cfg.source_type == "webcam":
            return f"Webcam #{cfg.webcam_id}"
        if cfg.source_type == "file":
            return Path(cfg.video_path).name if cfg.video_path else "Video File"
        if cfg.source_type == "upfall_trial":
            return cfg.trial_key or f"UP-Fall ({cfg.split})"
        return cfg.source_type

    def _push_pose_and_infer(self, pose_frame: np.ndarray) -> Dict[str, Any]:
        """Append normalized fused pose_frame to RingBuffer and run BiLSTM when due."""
        self._pose_buffer.append(pose_frame)
        buffer_len = len(self._pose_buffer)

        should_infer = (
            buffer_len == self._window_size
            and (self._frame_idx % max(1, self._config.infer_stride) == 0 or float(self._ema_probs.sum()) <= 1e-6)
        )

        if should_infer and self._model is not None:
            fused_window = np.array(self._pose_buffer, dtype=np.float32)
            feats = extract_features(
                fused_window,
                model_type=self._config.model_type,
                use_fe=self._config.use_fe,
            )
            x_tensor = torch.from_numpy(feats).unsqueeze(0).float().to(self.device)
            with torch.no_grad():
                logits, attn_weights = self._model(x_tensor)
                probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

            alpha = float(np.clip(self._config.ema_alpha, 0.05, 1.0))
            if float(self._ema_probs.sum()) <= 1e-6:
                self._ema_probs = probs.astype(np.float32)
            else:
                self._ema_probs = (alpha * probs + (1.0 - alpha) * self._ema_probs).astype(np.float32)
            self._raw_probs = probs.astype(np.float32)

            if attn_weights is not None:
                self._attn_weights = attn_weights.squeeze(0).detach().cpu().numpy().astype(np.float32)

        now = time.time()
        probs_sum = float(self._ema_probs.sum())
        if probs_sum > 1e-6:
            norm_probs = self._ema_probs / probs_sum
            fall_prob = float(norm_probs[FALL_CLASS_IDX])
            best_idx = int(np.argmax(norm_probs))
            pred_cls = CLASSES[best_idx]
            pred_prob = float(norm_probs[best_idx])
            if fall_prob >= self._config.fall_threshold:
                if (now - self._last_fall_alert_ts) > self._config.alert_hold_sec:
                    self._last_fall_log_ts = 0.0
                self._last_fall_alert_ts = now
                if (now - self._last_fall_log_ts) >= self._config.alert_hold_sec:
                    self._last_fall_log_ts = now
                    self._fall_logs.insert(
                        0,
                        {
                            "timestamp": datetime.now().strftime("%H:%M:%S"),
                            "source": self._source_label,
                            "frame_idx": int(self._frame_idx),
                            "fall_prob": round(fall_prob * 100.0, 1),
                            "model": f"{self._config.model_type.upper()} ({'FE' if self._config.use_fe else 'No-FE'})",
                            "status": "FALL DETECTED",
                        },
                    )
                    # Keep latest 100 log entries
                    if len(self._fall_logs) > 100:
                        self._fall_logs = self._fall_logs[:100]
        else:
            fall_prob = 0.0
            pred_cls = "warming_up"
            pred_prob = 0.0

        is_alert = (now - self._last_fall_alert_ts) <= self._config.alert_hold_sec
        return {
            "predicted_class": pred_cls,
            "predicted_prob": pred_prob,
            "fall_prob": fall_prob,
            "is_fall_alert": is_alert,
            "fps": self._fps,
            "buffer_size": buffer_len,
            "window_size": self._window_size,
            "model_type": self._config.model_type,
            "use_fe": self._config.use_fe,
            "feature_dim": self._feature_dim,
            "ground_truth_class": self._ground_truth_class,
        }

    def _publish_frame(self, annotated_bgr: np.ndarray, snapshot: Dict[str, Any]) -> None:
        hud_frame = draw_hud_overlay(annotated_bgr, snapshot)
        ok, buf = cv2.imencode(".jpg", hud_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            with self._lock:
                self._latest_jpeg = buf.tobytes()

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message
            self._is_running = False
            self._latest_jpeg = make_standby_jpeg(
                title="STREAM ERROR",
                subtitle=message,
                is_error=True,
            )

    def _run_loop(self) -> None:
        try:
            src = self._config.source_type
            if src in ("webcam", "file"):
                self._run_video_capture_loop()
            elif src == "upfall_trial":
                self._run_upfall_trial_loop()
            else:
                self._set_error(f"Unsupported source_type: {src}")
        except Exception as exc:
            self._set_error(f"{type(exc).__name__}: {exc}")
        finally:
            with self._lock:
                self._is_running = False

    def _run_video_capture_loop(self) -> None:
        cfg = self._config
        if cfg.source_type == "webcam":
            cap = cv2.VideoCapture(int(cfg.webcam_id))
            if not cap.isOpened():
                self._set_error(f"Cannot open webcam index {cfg.webcam_id}.")
                return
        else:
            if not cfg.video_path or not Path(cfg.video_path).is_file():
                self._set_error(f"Video file not found: {cfg.video_path}")
                return
            cap = cv2.VideoCapture(str(cfg.video_path))
            if not cap.isOpened():
                self._set_error(f"Cannot open video file: {cfg.video_path}")
                return

        processor = OnlineCameraProcessor(
            model_type=cfg.model_type,
            device=self.device,
            yolo_weights=cfg.yolo_weights,
            mp_variant=cfg.mp_variant,
            rot_tta=cfg.rot_tta,
        )

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cfg.source_type == "file" else 0
        with self._lock:
            self._total_frames = max(0, total_frames)
        target_dt = (1.0 / cfg.target_fps) if cfg.target_fps > 0 else 0.0
        ema_fps = 0.0
        idx = 0

        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    if cfg.source_type == "file" and cfg.loop and total_frames > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        processor.reset_tracker()
                        with self._lock:
                            self._frame_idx = 0
                            self._pose_buffer.clear()
                            self._ema_probs.fill(0.0)
                            self._raw_probs.fill(0.0)
                            self._attn_weights.fill(0.0)
                            self._last_fall_alert_ts = 0.0
                            self._last_fall_log_ts = 0.0
                        continue
                    break

                kp_norm, kp_pixel, bbox = processor.process_frame(frame)
                pose_frame = fuse_pose_frame(kp_norm, cam2_norm=None, model_type=cfg.model_type)

                with self._lock:
                    self._frame_idx += 1
                    snapshot = self._push_pose_and_infer(pose_frame)

                draw_skeleton_on_frame(frame, kp_pixel, model_type=cfg.model_type, bbox=bbox)
                self._publish_frame(frame, snapshot)

                elapsed = time.perf_counter() - t0
                if target_dt > 0 and elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
                dt = max(1e-4, time.perf_counter() - t0)
                inst_fps = 1.0 / dt
                ema_fps = inst_fps if ema_fps == 0.0 else (0.2 * inst_fps + 0.8 * ema_fps)
                with self._lock:
                    self._fps = ema_fps
        finally:
            cap.release()
            processor.close()

    def _run_upfall_trial_loop(self) -> None:
        cfg = self._config
        model_type = cfg.model_type
        meta_csv = KEYPOINTS_DIR / model_type / "metadata_all.csv"
        if not meta_csv.is_file():
            self._set_error(f"Metadata CSV not found: {meta_csv}")
            return

        df = pd.read_csv(meta_csv)
        if cfg.trial_key:
            sub_df = df[df["trial_key"] == cfg.trial_key]
        else:
            sub_df = df[df["split"] == cfg.split]
        if sub_df.empty:
            self._set_error(f"Trial not found (trial_key={cfg.trial_key}, split={cfg.split}).")
            return

        row = sub_df.iloc[0]
        trial_key = str(row["trial_key"])
        gt_class = str(row["class_name"])
        npy_path = KEYPOINTS_DIR / str(row["npy_rel_path"])
        if not npy_path.is_file():
            self._set_error(f"Keypoints file missing: {npy_path}")
            return

        raw_trial_dir = _check_trial_has_raw_images(trial_key)
        if raw_trial_dir is not None:
            self._run_upfall_raw_images(raw_trial_dir, trial_key, gt_class)
            return

        kps_all = np.load(npy_path).astype(np.float32)  # (T, 34|66, 3)
        T = int(kps_all.shape[0])
        n_kp_per_cam = 17 if model_type == "yolo" else 33

        with self._lock:
            self._total_frames = T
            self._ground_truth_class = gt_class
            self._source_label = f"{trial_key} ({row['activity_name']})"

        target_dt = (1.0 / cfg.target_fps) if cfg.target_fps > 0 else 0.0
        ema_fps = 0.0

        idx = 0
        while not self._stop_event.is_set():
            if idx >= T:
                if cfg.loop:
                    idx = 0
                    with self._lock:
                        self._pose_buffer.clear()
                        self._frame_idx = 0
                        self._ema_probs.fill(0.0)
                        self._raw_probs.fill(0.0)
                        self._attn_weights.fill(0.0)
                        self._last_fall_alert_ts = 0.0
                        self._last_fall_log_ts = 0.0
                else:
                    break

            t0 = time.perf_counter()
            pose_frame = kps_all[idx]

            with self._lock:
                self._frame_idx = idx + 1
                snapshot = self._push_pose_and_infer(pose_frame)

            cam1_kp = pose_frame[:n_kp_per_cam]
            cam2_kp = pose_frame[n_kp_per_cam:]
            view1 = render_normalized_camera_view(cam1_kp, model_type=model_type, cam_label="Camera 1 (Norm)")
            view2 = render_normalized_camera_view(cam2_kp, model_type=model_type, cam_label="Camera 2 (Norm)")
            combined = np.hstack([view1, view2])

            self._publish_frame(combined, snapshot)

            idx += 1
            elapsed = time.perf_counter() - t0
            if target_dt > 0 and elapsed < target_dt:
                time.sleep(target_dt - elapsed)
            dt = max(1e-4, time.perf_counter() - t0)
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps == 0.0 else (0.2 * inst_fps + 0.8 * ema_fps)
            with self._lock:
                self._fps = ema_fps

    def _run_upfall_raw_images(self, trial_dir: Path, trial_key: str, gt_class: str) -> None:
        """Run dual-camera OnlineCameraProcessor directly on raw UP-Fall images if downloaded."""
        cfg = self._config
        cam1_paths, cam2_paths = _get_upfall_frame_paths(trial_dir)
        if not cam1_paths or not cam2_paths:
            self._set_error(f"Missing Camera1/Camera2 images in {trial_dir}")
            return

        T = min(len(cam1_paths), len(cam2_paths))
        proc1 = OnlineCameraProcessor(
            model_type=cfg.model_type,
            device=self.device,
            yolo_weights=cfg.yolo_weights,
            mp_variant=cfg.mp_variant,
            rot_tta=cfg.rot_tta,
        )
        proc2 = OnlineCameraProcessor(
            model_type=cfg.model_type,
            device=self.device,
            yolo_weights=cfg.yolo_weights,
            mp_variant=cfg.mp_variant,
            rot_tta=False,
        )

        with self._lock:
            self._total_frames = T
            self._ground_truth_class = gt_class
            self._source_label = f"{trial_key} (Live Dual-Cam)"

        target_dt = (1.0 / cfg.target_fps) if cfg.target_fps > 0 else 0.0
        ema_fps = 0.0
        idx = 0

        try:
            while not self._stop_event.is_set():
                if idx >= T:
                    if cfg.loop:
                        idx = 0
                        proc1.reset_tracker()
                        proc2.reset_tracker()
                        with self._lock:
                            self._pose_buffer.clear()
                            self._frame_idx = 0
                            self._ema_probs.fill(0.0)
                            self._raw_probs.fill(0.0)
                            self._attn_weights.fill(0.0)
                            self._last_fall_alert_ts = 0.0
                            self._last_fall_log_ts = 0.0
                    else:
                        break

                t0 = time.perf_counter()
                img1 = cv2.imread(str(cam1_paths[idx]))
                img2 = cv2.imread(str(cam2_paths[idx]))
                if img1 is None or img2 is None:
                    idx += 1
                    continue

                kp1_norm, kp1_px, bbox1 = proc1.process_frame(img1)
                kp2_norm, kp2_px, bbox2 = proc2.process_frame(img2)
                pose_frame = fuse_pose_frame(kp1_norm, cam2_norm=kp2_norm, model_type=cfg.model_type)

                with self._lock:
                    self._frame_idx = idx + 1
                    snapshot = self._push_pose_and_infer(pose_frame)

                draw_skeleton_on_frame(img1, kp1_px, model_type=cfg.model_type, bbox=bbox1)
                draw_skeleton_on_frame(img2, kp2_px, model_type=cfg.model_type, bbox=bbox2)

                target_h = 360
                r1 = cv2.resize(img1, (int(img1.shape[1] * target_h / img1.shape[0]), target_h))
                r2 = cv2.resize(img2, (int(img2.shape[1] * target_h / img2.shape[0]), target_h))
                combined = np.hstack([r1, r2])
                self._publish_frame(combined, snapshot)

                idx += 1
                elapsed = time.perf_counter() - t0
                if target_dt > 0 and elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
                dt = max(1e-4, time.perf_counter() - t0)
                inst_fps = 1.0 / dt
                ema_fps = inst_fps if ema_fps == 0.0 else (0.2 * inst_fps + 0.8 * ema_fps)
                with self._lock:
                    self._fps = ema_fps
        finally:
            proc1.close()
            proc2.close()
