import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from mediapipe.tasks.python import vision
from mediapipe.tasks import python
try:
    from .normalize_skeleton import normalize_skeleton
    from .pose_sequence import nms_detections
except (ImportError, ValueError):
    from normalize_skeleton import normalize_skeleton
    from pose_sequence import nms_detections


MODEL_PATH = Path(__file__).resolve().parent.parent / "models"

# Ưu tiên pose_landmarker_full.task để tăng tốc độ gấp 3-4 lần so với heavy mà vẫn giữ độ chuẩn xác cao
if (MODEL_PATH / "pose_landmarker_full.task").exists():
    MODEL_NAME = MODEL_PATH / "pose_landmarker_full.task"
elif (MODEL_PATH / "pose_landmarker_heavy.task").exists():
    MODEL_NAME = MODEL_PATH / "pose_landmarker_heavy.task"
else:
    MODEL_NAME = MODEL_PATH / "pose_landmarker_lite.task"


def get_model(
    model_name=MODEL_NAME,
    min_detection_confidence=0.20,
    min_presence_confidence=0.20,
):
    """Khởi tạo MediaPipe PoseLandmarker."""
    base_options = python.BaseOptions(model_asset_path=str(model_name))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        min_pose_detection_confidence=float(min_detection_confidence),
        min_pose_presence_confidence=float(min_presence_confidence),
        num_poses=4,
    )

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


def _is_in_exclusion_or_observer_zone(det, W, H, exclusion_zones=None):
    """Kiểm tra xem detection có nằm trong exclusion_zones hoặc góc người quan sát (áo đỏ) ở nền không."""
    cx, cy = float(det["centroid"][0]), float(det["centroid"][1])
    x1, y1, x2, y2 = det["bbox"]
    bh = float(y2 - y1)

    if exclusion_zones:
        for z_x1, z_y1, z_x2, z_y2 in exclusion_zones:
            if max(z_x1, z_x2, z_y1, z_y2) <= 1.0 and W > 0 and H > 0:
                if z_x1 <= (cx / W) <= z_x2 and z_y1 <= (cy / H) <= z_y2:
                    return True
            else:
                if z_x1 <= cx <= z_x2 and z_y1 <= cy <= z_y2:
                    return True

    if W > 0 and H > 0:
        if (cx / W) > 0.64 and (cy / H) < 0.52 and (bh / H) < 0.36:
            return True

    return False


def extract_mediapipe_detections(
    image_paths,
    mp_pose,
    conf=0.15,
    rot_tta=True,
    min_span_ratio=0.16,
    exclusion_zones=None,
):
    """Extract every person detected by MediaPipe Pose in each frame.

    Hỗ trợ Fallback Rotation Test-Time Augmentation (rot_tta=True):
    - Ở góc 0°, giữ nguyên các detection hợp lệ (kể cả người ở sát mép ảnh khi đi bộ)
      và luôn lọc qua NMS đa tiêu chí.
    - Nếu góc 0° không tìm thấy người mục tiêu, tự động xoay ảnh (90° CW, 90° CCW, 180°)
      kèm bộ lọc kích thước giải phẫu (min_span_ratio, body_len) để cứu các frame ngã
      mà không bắt nhầm nhiễu nền.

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

        H, W = img.shape[:2]
        min_span = float(min(H, W)) * float(min_span_ratio)
        min_span_0 = float(min(H, W)) * 0.05
        candidates = []
        orientations = [0, 1, 2, 3] if rot_tta else [0]

        for rot_mode in orientations:
            # Nếu đã chạy xong ±90° (rot_mode 1, 2) và đã tìm thấy người mục tiêu thì không cần chạy 180° (rot_mode 3)
            if rot_mode == 3:
                fg_found = [
                    det for det in candidates
                    if not _is_in_exclusion_or_observer_zone(det, W, H, exclusion_zones)
                ]
                if fg_found:
                    break

            if rot_mode == 0:
                cur_img = img
            elif rot_mode == 1:
                cur_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            elif rot_mode == 2:
                cur_img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            else:
                cur_img = cv2.rotate(img, cv2.ROTATE_180)

            cur_h, cur_w = cur_img.shape[:2]
            img_rgb = cv2.cvtColor(cur_img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))
            result = mp_pose.detect(mp_image)
            pose_landmarks = getattr(result, "pose_landmarks", None) or []

            for pose in pose_landmarks:
                if not pose:
                    continue

                keypoints = np.zeros((33, 3), dtype=np.float32)
                visibility_values = []
                presence_values = []

                for i, lm in enumerate(pose[:33]):
                    # Chuyen toa do normalized sang pixel trong ảnh hiện tại
                    keypoints[i, 0] = float(lm.x) * cur_w
                    keypoints[i, 1] = float(lm.y) * cur_h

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
                raw_score = float(np.mean(confidence_values)) if confidence_values else 1.0
                min_req_conf = conf if rot_mode == 0 else max(conf, 0.35)
                if raw_score < min_req_conf:
                    continue

                # Ánh xạ ngược toạ độ nếu ảnh bị xoay
                kp_orig = keypoints.copy()
                if rot_mode == 1:  # CW 90: x = rot_y, y = H - 1 - rot_x
                    kp_orig[:, 0] = keypoints[:, 1]
                    kp_orig[:, 1] = float(H - 1) - keypoints[:, 0]
                elif rot_mode == 2:  # CCW 90: x = W - 1 - rot_y, y = rot_x
                    kp_orig[:, 0] = float(W - 1) - keypoints[:, 1]
                    kp_orig[:, 1] = keypoints[:, 0]
                elif rot_mode == 3:  # 180: x = W - 1 - rot_x, y = H - 1 - rot_y
                    kp_orig[:, 0] = float(W - 1) - keypoints[:, 0]
                    kp_orig[:, 1] = float(H - 1) - keypoints[:, 1]

                # Uu tien landmark nhin thay ro; fallback sang toan bo landmarks.
                bbox_points = kp_orig[kp_orig[:, 2] >= 0.1, :2]
                bbox_points = bbox_points[np.isfinite(bbox_points).all(axis=1)]
                if bbox_points.size == 0:
                    bbox_points = kp_orig[:, :2]
                    bbox_points = bbox_points[np.isfinite(bbox_points).all(axis=1)]
                if bbox_points.size == 0:
                    continue

                x1 = float(np.min(bbox_points[:, 0]))
                y1 = float(np.min(bbox_points[:, 1]))
                x2 = float(np.max(bbox_points[:, 0]))
                y2 = float(np.max(bbox_points[:, 1]))

                # Clamp bbox vao kich thuoc anh goc.
                bbox = (
                    float(np.clip(x1, 0.0, W)),
                    float(np.clip(y1, 0.0, H)),
                    float(np.clip(x2, 0.0, W)),
                    float(np.clip(y2, 0.0, H)),
                )

                bw = bbox[2] - bbox[0]
                bh = bbox[3] - bbox[1]
                span = max(bw, bh)
                sh_mid = 0.5 * (kp_orig[11, :2] + kp_orig[12, :2])
                hip_mid = 0.5 * (kp_orig[23, :2] + kp_orig[24, :2])
                ank_mid = 0.5 * (kp_orig[27, :2] + kp_orig[28, :2])
                torso_len = float(np.linalg.norm(sh_mid - hip_mid))
                leg_len = float(np.linalg.norm(hip_mid - ank_mid))
                body_len = torso_len + leg_len

                if rot_mode == 0:
                    # Ở góc 0°, chỉ lọc chấm nhiễu quá nhỏ để giữ nguyên người ở rìa ảnh (Act 6 Walking)
                    if span < min_span_0:
                        continue
                else:
                    # Ở góc xoay != 0°, lọc chặt các bbox co cụm/ảo giác nền hoặc lơ lửng ở nửa trên (cửa sổ/tường)
                    if span < min_span or body_len < min_span * 0.65:
                        continue
                    cy_rot = 0.5 * (bbox[1] + bbox[3])
                    if H > 0 and (cy_rot / float(H)) < 0.52:
                        continue

                # Ưu tiên góc gốc 0° (rot_weight = 1.0) so với góc xoay (rot_weight = 0.80)
                rot_weight = 1.0 if rot_mode == 0 else 0.80
                anat_factor = min(1.2, body_len / max(1.0, float(min(H, W)) * 0.25))
                score = float(raw_score * rot_weight * (0.7 + 0.3 * anat_factor))

                candidates.append(
                    {
                        "bbox": bbox,
                        "centroid": np.array([(bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0], dtype=np.float32),
                        "keypoints": kp_orig,
                        "score": score,
                    }
                )

            # Fallback Rotation TTA: nếu góc gốc 0° đã tìm thấy người mục tiêu (ngoài vùng observer)
            # thì giữ nguyên, không chạy xoay ảnh để tránh làm biến dạng skeleton hoặc bắt nhầm nền.
            if rot_mode == 0:
                fg_candidates = [
                    det for det in candidates
                    if not _is_in_exclusion_or_observer_zone(det, W, H, exclusion_zones)
                ]
                if fg_candidates:
                    break

        if len(candidates) > 1:
            # Nếu lấy từ góc xoay fallback (không có fg ở góc 0°), chỉ giữ 1 fg tốt nhất để tránh tách track
            fg_cands = [
                det for det in candidates
                if not _is_in_exclusion_or_observer_zone(det, W, H, exclusion_zones)
            ]
            bg_cands = [
                det for det in candidates
                if _is_in_exclusion_or_observer_zone(det, W, H, exclusion_zones)
            ]
            if len(fg_cands) > 1 and all(det.get("score", 0.0) < 0.85 for det in fg_cands):
                fg_cands.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
                candidates = [fg_cands[0]] + bg_cands
            detections_by_frame.append(nms_detections(candidates, iou_thresh=0.25, ios_thresh=0.60, dist_thresh=25.0))
        else:
            detections_by_frame.append(candidates)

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
