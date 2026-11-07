import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from mediapipe.tasks.python import vision
from mediapipe.tasks import python
from .normalize_skeleton import normalize_skeleton


MODEL_PATH = Path(__file__).resolve().parent.parent / "models"

MODEL_NAME = MODEL_PATH / "pose_landmarker_lite.task"

def get_model(model_name=MODEL_NAME):
    base_options = python.BaseOptions(model_asset_path=str(model_name))
    options = vision.PoseLandmarkerOptions(base_options=base_options, min_pose_detection_confidence=0.5, num_poses=4)

    mediapipe_pose = vision.PoseLandmarker.create_from_options(options)

    return mediapipe_pose

def extract_mediapipe_keypoints(image_paths, mp_pose):
    T = len(image_paths)
    n_kp = 33
    kps = np.zeros((T, n_kp, 3), dtype=np.float32)

    for t, img_path in enumerate(image_paths):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        result = mp_pose.detect(mp_image)

        if result.pose_landmarks:
            for i, lm in enumerate(result.pose_landmarks[0]):
                kps[t, i, 0] = lm.x       # 0-1
                kps[t, i, 1] = lm.y       # 0-1
                kps[t, i, 2] = lm.visibility  # 0-1

    return kps


def extract_mediapipe_detections(image_paths, mp_pose, conf=0.20):
    """Extract every person detected by MediaPipe Pose in each frame.

    Returns one list per input image. Each detection contains a pixel-space
    bounding box, a (33, 3) keypoint array, and a confidence score.
    """
    detections_by_frame = []

    for img_path in image_paths:
        frame_detections = []
        img = cv2.imread(str(img_path))
        if img is None:
            # Frame khong doc duoc: giu nguyen do dai output.
            detections_by_frame.append(frame_detections)
            continue

        h, w = img.shape[:2]
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        result = mp_pose.detect(mp_image)
        pose_landmarks = getattr(result, "pose_landmarks", None) or []

        for pose in pose_landmarks:
            if not pose:
                continue

            keypoints = np.zeros((33, 3), dtype=np.float32)
            visibility_values = []
            presence_values = []

            for i, lm in enumerate(pose[:33]):
                # Chuyen toa do normalized sang pixel de doi chieu voi YOLO.
                keypoints[i, 0] = float(lm.x) * w
                keypoints[i, 1] = float(lm.y) * h

                visibility = getattr(lm, "visibility", None)
                visibility_value = float(visibility) if visibility is not None else 0.0
                keypoints[i, 2] = visibility_value
                if visibility is not None:
                    visibility_values.append(visibility_value)

                presence = getattr(lm, "presence", None)
                presence_value = float(presence) if presence is not None else 0.0
                if presence_value != 0.0:
                    presence_values.append(presence_value)

            confidence_values = visibility_values + presence_values
            score = float(np.mean(confidence_values)) if confidence_values else 1.0
            if score < conf:
                continue

            # Uu tien landmark nhin thay ro; fallback sang toan bo landmarks.
            bbox_points = keypoints[keypoints[:, 2] >= 0.1, :2]
            bbox_points = bbox_points[np.isfinite(bbox_points).all(axis=1)]
            if bbox_points.size == 0:
                bbox_points = keypoints[:, :2]
                bbox_points = bbox_points[np.isfinite(bbox_points).all(axis=1)]
            if bbox_points.size == 0:
                continue

            x1 = float(np.min(bbox_points[:, 0]))
            y1 = float(np.min(bbox_points[:, 1]))
            x2 = float(np.max(bbox_points[:, 0]))
            y2 = float(np.max(bbox_points[:, 1]))

            # Clamp bbox vao kich thuoc anh goc.
            bbox = (
                float(np.clip(x1, 0.0, w)),
                float(np.clip(y1, 0.0, h)),
                float(np.clip(x2, 0.0, w)),
                float(np.clip(y2, 0.0, h)),
            )

            frame_detections.append(
                {"bbox": bbox, "keypoints": keypoints, "score": score}
            )

        detections_by_frame.append(frame_detections)

    return detections_by_frame


def extract_keypoints(image_path, model):
    """Backwards-compatible wrapper: 1 image -> (33, 4) landmarks.

    Giu lai de notebook cu (test.ipynb) va code cu van chay duoc.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    mp_result = model.detect(mp_image)

    if mp_result is None or not mp_result.pose_landmarks:
        return None

    return np.array(
        [[lm.x, lm.y, lm.z, lm.visibility] for lm in mp_result.pose_landmarks[0]]
    )


def normalize_mediapipe(keypoints):
    """Normalize 1 frame hoặc sequence keypoints cua MediaPipe (33 kp).

    Chap nhan keypoints dang (n_kp, 3) hoac (n_kp, 4) [x, y, (z), visibility].
    """
    kp = np.asarray(keypoints, dtype=np.float32)
    if kp.ndim >= 2 and kp.shape[-1] == 4:
        # Bo z depth, giu x, y, visibility
        kp = kp[..., :3]
    return normalize_skeleton(
        keypoints=kp,
        left_hip_idx=23,
        right_hip_idx=24,
        left_shoulder_idx=11,
        right_shoulder_idx=12,
    )
