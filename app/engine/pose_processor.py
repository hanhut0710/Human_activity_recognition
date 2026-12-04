"""
app/engine/pose_processor.py

Online single-frame Pose Detection -> PersonTracker -> Validity Check ->
Skeleton Normalization using cached pose models from ModelRegistry.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from app.engine.model_registry import ModelRegistry
from preprocessing.normalize_skeleton import MP_INDICES, YOLO_INDICES, normalize_single_frame
from preprocessing.pose_sequence import PersonTracker, nms_detections


def is_pose_valid(
    kp: np.ndarray,
    model_type: str = "yolo",
    frame_size: Optional[Tuple[int, int]] = None,
) -> bool:
    """Validate single-frame pixel-space keypoints."""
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


def fuse_pose_frame(
    cam1_norm: np.ndarray,
    cam2_norm: Optional[np.ndarray] = None,
    model_type: str = "yolo",
) -> np.ndarray:
    """Fuse normalized single-frame skeletons from Camera 1 and Camera 2 (zero-pad if single cam)."""
    n_kp = 17 if model_type == "yolo" else 33
    c1 = np.asarray(cam1_norm, dtype=np.float32).reshape(n_kp, 3)
    if cam2_norm is None:
        c2 = np.zeros((n_kp, 3), dtype=np.float32)
    else:
        c2 = np.asarray(cam2_norm, dtype=np.float32).reshape(n_kp, 3)
    return np.concatenate([c1, c2], axis=0).astype(np.float32)


class OnlineCameraProcessor:
    """Tracks the main subject on a single camera stream using a shared cached detector."""

    def __init__(
        self,
        registry: ModelRegistry,
        model_type: str = "yolo",
        yolo_weights: str = "yolo11m-pose.pt",
        mp_variant: str = "full",
        rot_tta: bool = False,
    ) -> None:
        self.registry = registry
        self.model_type = model_type
        self.rot_tta = rot_tta

        self.n_kp = 17 if model_type == "yolo" else 33
        self._norm_indices = YOLO_INDICES if model_type == "yolo" else MP_INDICES
        self.tracker = PersonTracker(iou_thresh=0.3, centroid_thresh=0.25, max_misses=30, min_hits=1)
        self.target_track_id: Optional[int] = None
        self.last_valid_centroid: Optional[np.ndarray] = None

        if model_type == "yolo":
            self.pose_model, self.yolo_dev = registry.get_yolo_pose(yolo_weights)
            self._mp_module = None
        elif model_type == "mediapipe":
            self.pose_model, self._mp_module = registry.get_mediapipe_pose(mp_variant)
            self.yolo_dev = "cpu"
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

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
        """Detect, track, validate, and normalize skeleton for one BGR frame."""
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

        if not is_pose_valid(candidate, model_type=self.model_type, frame_size=frame_size):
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
