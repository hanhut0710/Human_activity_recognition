"""
app/engine/video_sources.py

Unified frame & pose source abstractions for:
1. UPFallTrialSource: Fast Hybrid Mode (pre-extracted keypoints.npy for instant 25-30 FPS
   inference + raw Camera1/Camera2 backdrop images when available, or 2D skeleton viewport),
   with optional live pose detection mode.
2. VideoFileSource: Local/uploaded video files using cached OnlineCameraProcessor.
3. WebcamSource: Live webcam capture using cached OnlineCameraProcessor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config.Config import DATASET_DIR, KEYPOINTS_DIR
from app.engine.model_registry import ModelRegistry
from app.engine.pose_processor import OnlineCameraProcessor, fuse_pose_frame
from app.engine.renderer import draw_skeleton_on_frame, render_normalized_camera_view

_IMG_EXTS = {".jpg", ".jpeg", ".png"}


def get_upfall_frame_paths(trial_key: str) -> Tuple[Optional[List[Path]], Optional[List[Path]]]:
    """Return sorted (cam1_paths, cam2_paths) if raw UP-Fall images exist on disk."""
    try:
        parts = trial_key.split("_")
        sub_id = int(parts[0].replace("sub", ""))
        act_id = int(parts[1].replace("act", ""))
        trial_id = int(parts[2].replace("trial", ""))
    except (IndexError, ValueError):
        return None, None

    trial_dir = DATASET_DIR / f"Subject{sub_id}" / f"Activity{act_id}" / f"Trial{trial_id}"
    cam1_dir = trial_dir / "Camera1"
    cam2_dir = trial_dir / "Camera2"
    cam1 = sorted([p for p in cam1_dir.iterdir() if p.suffix.lower() in _IMG_EXTS]) if cam1_dir.is_dir() else []
    cam2 = sorted([p for p in cam2_dir.iterdir() if p.suffix.lower() in _IMG_EXTS]) if cam2_dir.is_dir() else []
    if not cam1 or not cam2:
        return None, None
    return cam1, cam2


class BaseVideoSource:
    """Common interface for all HAR demo video/pose sources."""

    total_frames: int = 0
    ground_truth_class: Optional[str] = None
    source_label: str = "Source"

    def read_step(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Read next frame step.
        Returns: (ok, pose_frame_fused, display_bgr_frame)
        """
        raise NotImplementedError

    def reset(self) -> bool:
        """Reset to frame 0 for looped playback. Returns False if not resettable."""
        return False

    def close(self) -> None:
        pass


class UPFallTrialSource(BaseVideoSource):
    """
    Fast UP-Fall Trial playback:
    - Default (live_pose_on_trial=False): uses pre-extracted keypoints.npy for instant BiLSTM
      inference (no redundant YOLO/MediaPipe runs!) and displays raw Camera1/Camera2 images
      side-by-side (or 2D normalized skeleton viewports if raw images aren't present).
    - Optional (live_pose_on_trial=True): runs cached OnlineCameraProcessor live on raw images.
    """

    def __init__(
        self,
        trial_record: Dict[str, Any],
        model_type: str,
        registry: ModelRegistry,
        live_pose_on_trial: bool = False,
        yolo_weights: str = "yolo11m-pose.pt",
        mp_variant: str = "full",
        rot_tta: bool = False,
    ) -> None:
        self.model_type = model_type
        self.n_kp_per_cam = 17 if model_type == "yolo" else 33
        self.trial_key = str(trial_record["trial_key"])
        self.ground_truth_class = str(trial_record["class_name"])
        self._idx = 0

        npy_rel = str(trial_record.get("npy_rel_path", ""))
        npy_path = KEYPOINTS_DIR / npy_rel
        if not npy_path.is_file():
            raise FileNotFoundError(f"Keypoints file missing: {npy_path}")

        self._kps_all = np.load(npy_path).astype(np.float32)
        self._cam1_paths, self._cam2_paths = get_upfall_frame_paths(self.trial_key)
        self._has_raw = self._cam1_paths is not None and self._cam2_paths is not None
        self._live_pose = bool(live_pose_on_trial and self._has_raw)

        if self._has_raw:
            self.total_frames = min(int(self._kps_all.shape[0]), len(self._cam1_paths), len(self._cam2_paths))
        else:
            self.total_frames = int(self._kps_all.shape[0])

        self._proc1: Optional[OnlineCameraProcessor] = None
        self._proc2: Optional[OnlineCameraProcessor] = None
        if self._live_pose:
            self._proc1 = OnlineCameraProcessor(
                registry=registry,
                model_type=model_type,
                yolo_weights=yolo_weights,
                mp_variant=mp_variant,
                rot_tta=rot_tta,
            )
            self._proc2 = OnlineCameraProcessor(
                registry=registry,
                model_type=model_type,
                yolo_weights=yolo_weights,
                mp_variant=mp_variant,
                rot_tta=False,
            )
            self.source_label = f"{self.trial_key} (Live Dual-Cam)"
        elif self._has_raw:
            self.source_label = f"{self.trial_key} ({trial_record.get('activity_name', '')} | Fast Hybrid)"
        else:
            self.source_label = f"{self.trial_key} ({trial_record.get('activity_name', '')} | 2D Norm)"

    def reset(self) -> bool:
        self._idx = 0
        if self._proc1 is not None:
            self._proc1.reset_tracker()
        if self._proc2 is not None:
            self._proc2.reset_tracker()
        return True

    def read_step(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        if self._idx >= self.total_frames:
            return False, None, None

        i = self._idx
        self._idx += 1

        if self._has_raw and self._cam1_paths and self._cam2_paths:
            img1 = cv2.imread(str(self._cam1_paths[i]))
            img2 = cv2.imread(str(self._cam2_paths[i]))
            if img1 is not None and img2 is not None:
                if self._live_pose and self._proc1 is not None and self._proc2 is not None:
                    kp1_norm, kp1_px, bbox1 = self._proc1.process_frame(img1)
                    kp2_norm, kp2_px, bbox2 = self._proc2.process_frame(img2)
                    pose_frame = fuse_pose_frame(kp1_norm, cam2_norm=kp2_norm, model_type=self.model_type)
                    draw_skeleton_on_frame(img1, kp1_px, model_type=self.model_type, bbox=bbox1)
                    draw_skeleton_on_frame(img2, kp2_px, model_type=self.model_type, bbox=bbox2)
                else:
                    # Fast Hybrid Mode: zero pose-detector overhead, instant 25-30 FPS
                    pose_frame = self._kps_all[i]

                target_h = 360
                r1 = cv2.resize(img1, (int(img1.shape[1] * target_h / img1.shape[0]), target_h))
                r2 = cv2.resize(img2, (int(img2.shape[1] * target_h / img2.shape[0]), target_h))
                cv2.putText(r1, "Camera 1", (10, target_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 240, 255), 2, cv2.LINE_AA)
                cv2.putText(r2, "Camera 2", (10, target_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 240, 255), 2, cv2.LINE_AA)
                return True, pose_frame, np.hstack([r1, r2])

        # Fallback: 2D normalized skeleton canvas
        pose_frame = self._kps_all[i]
        cam1_kp = pose_frame[: self.n_kp_per_cam]
        cam2_kp = pose_frame[self.n_kp_per_cam :]
        view1 = render_normalized_camera_view(cam1_kp, model_type=self.model_type, cam_label="Camera 1 (Norm)")
        view2 = render_normalized_camera_view(cam2_kp, model_type=self.model_type, cam_label="Camera 2 (Norm)")
        return True, pose_frame, np.hstack([view1, view2])


class OpenCVCaptureSource(BaseVideoSource):
    """Single-camera capture source for Live Webcam or uploaded Video File."""

    def __init__(
        self,
        source_type: str,
        registry: ModelRegistry,
        model_type: str,
        webcam_id: int = 0,
        video_path: Optional[str] = None,
        yolo_weights: str = "yolo11m-pose.pt",
        mp_variant: str = "full",
        rot_tta: bool = False,
    ) -> None:
        self.source_type = source_type
        self.model_type = model_type
        self.ground_truth_class = None

        if source_type == "webcam":
            self._cap = cv2.VideoCapture(int(webcam_id))
            if not self._cap.isOpened():
                raise RuntimeError(f"Cannot open webcam index {webcam_id}.")
            self.total_frames = 0
            self.source_label = f"Webcam #{webcam_id}"
        else:
            if not video_path or not Path(video_path).is_file():
                raise FileNotFoundError(f"Video file not found: {video_path}")
            self._cap = cv2.VideoCapture(str(video_path))
            if not self._cap.isOpened():
                raise RuntimeError(f"Cannot open video file: {video_path}")
            self.total_frames = max(0, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            self.source_label = Path(video_path).name

        self._processor = OnlineCameraProcessor(
            registry=registry,
            model_type=model_type,
            yolo_weights=yolo_weights,
            mp_variant=mp_variant,
            rot_tta=rot_tta,
        )

    def reset(self) -> bool:
        if self.source_type == "file" and self.total_frames > 0:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._processor.reset_tracker()
            return True
        return False

    def read_step(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        ret, frame = self._cap.read()
        if not ret or frame is None:
            return False, None, None

        kp_norm, kp_pixel, bbox = self._processor.process_frame(frame)
        pose_frame = fuse_pose_frame(kp_norm, cam2_norm=None, model_type=self.model_type)
        draw_skeleton_on_frame(frame, kp_pixel, model_type=self.model_type, bbox=bbox)
        return True, pose_frame, frame

    def close(self) -> None:
        try:
            self._cap.release()
        except Exception:
            pass
