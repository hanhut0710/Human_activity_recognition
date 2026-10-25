import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from .normalize_skeleton import normalize_skeleton


MODEL_PATH = Path(__file__).resolve().parent.parent / "models"

MODEL_NAME = MODEL_PATH / "yolo11m-pose.pt"

DEVICE = "0"
IMAGE_SIZE = 640

def get_model(model_name=MODEL_NAME) -> YOLO:
    return YOLO(model_name)

def extract_yolo_keypoints(image_paths, yolo_model):
    """
    Args:
        image_paths: list[Path] of image files
        yolo_model: loaded YOLO model
    Returns:
        np.ndarray (T, 17, 3) với [x, y, conf]
        Nếu 0 người detect → zeros
        Nếu >1 người → chọn bbox lớn nhất (gần camera nhất)
    """
    T = len(image_paths)
    n_kp = 17
    kps = np.zeros((T, n_kp, 3), dtype=np.float32)

    if T == 0:
        return kps

    # YOLO có thể batch nhiều ảnh 1 lần - nhanh hơn nhiều
    results = yolo_model(image_paths, verbose=False, batch=T, device=DEVICE)

    for t, r in enumerate(results):
        if r.keypoints is None or len(r.keypoints) == 0:
            continue  # keep zeros

        if len(r.keypoints) > 1:
            # Multi-person: chọn bbox lớn nhất
            boxes = r.boxes.xywh.cpu().numpy()  # (N, 4) center_x, center_y, w, h
            areas = boxes[:, 2] * boxes[:, 3]
            best_idx = int(areas.argmax())
        else:
            best_idx = 0

        # r.keypoints[i].data: (1, 17, 3) -> lấy (17, 3)
        kp_data = r.keypoints[best_idx].data[0].cpu().numpy()
        kps[t] = kp_data

    return kps


def extract_keypoints(image_path, model):
    """Backwards-compatible wrapper: 1 image -> (17, 3) keypoints.

    Giu lai de notebook cu (test.ipynb) va code cu van chay duoc.
    """
    import cv2 as _cv2

    image = _cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    results = model.predict(image, imgsz=IMAGE_SIZE, device=DEVICE, verbose=False)
    result = results[0]

    if result.keypoints is None or len(result.keypoints.xy) == 0:
        return None

    xy = result.keypoints.xy[0].cpu().numpy()
    if result.keypoints.conf is not None:
        conf = result.keypoints.conf[0].cpu().numpy()
    else:
        conf = np.ones((xy.shape[0],), dtype=np.float32)

    return np.concatenate([xy, conf[:, None]], axis=1)


def normalize_yolo(keypoints):
    """Normalize 1 frame hoặc sequence keypoints cua YOLO (17 kp)."""
    return normalize_skeleton(
        keypoints=keypoints,
        left_hip_idx=11,
        right_hip_idx=12,
        left_shoulder_idx=5,
        right_shoulder_idx=6,
    )


