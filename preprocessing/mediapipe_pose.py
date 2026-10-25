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
