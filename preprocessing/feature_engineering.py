"""
preprocessing/feature_engineering.py

Module Feature Engineering dùng chung cho cả quá trình Huấn luyện (Training)
và Hệ thống Demo Real-time (FastAPI / Streamlit).

Các bước xử lý trên mảng keypoints fused (T, V, 3):
1. Khử khớp rác & Sửa lỗi Scale Explosion (Scale Rectification)
2. Đặc trưng động học bậc 1: Vận tốc tức thời (dx, dy)
3. Đặc trưng hình học toàn cục cơ thể (Body-level Geometric Features)
4. Tùy chọn lọc cửa sổ động học cho lớp 'fall' khi cắt dataset
"""

import numpy as np
from typing import Tuple, Optional, Dict, Any

try:
    from config.Config import (
        CLIP_COORD_VAL,
        MIN_KP_CONF,
        YOLO_JOINTS,
        MP_JOINTS,
        FEATURE_DIMS,
    )
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config.Config import (
        CLIP_COORD_VAL,
        MIN_KP_CONF,
        YOLO_JOINTS,
        MP_JOINTS,
        FEATURE_DIMS,
    )


def rectify_single_camera(
    kps_cam: np.ndarray,
    model_type: str = 'yolo',
    min_conf: float = MIN_KP_CONF,
    clip_val: float = CLIP_COORD_VAL,
) -> np.ndarray:
    """
    Sửa lỗi bùng nổ scale do vai bị trùng nhau ở góc nhìn nghiêng/ngã,
    và xóa sạch khớp có độ tự tin thấp về 0.

    Args:
        kps_cam: (T, n_kp, 3) gồm [x, y, conf]
        model_type: 'yolo' hoặc 'mediapipe'
        min_conf: ngưỡng tin cậy tối thiểu
        clip_val: ngưỡng kẹp tọa độ [-clip_val, clip_val]
    Returns:
        out_cam: (T, n_kp, 3) sạch scale và tọa độ ổn định
    """
    T, n_kp, c = kps_cam.shape
    out_cam = np.zeros_like(kps_cam, dtype=np.float32)

    if model_type == 'yolo':
        ls_idx, rs_idx = YOLO_JOINTS['left_shoulder'], YOLO_JOINTS['right_shoulder']
        lh_idx, rh_idx = YOLO_JOINTS['left_hip'], YOLO_JOINTS['right_hip']
    else:
        ls_idx, rs_idx = MP_JOINTS['left_shoulder'], MP_JOINTS['right_shoulder']
        lh_idx, rh_idx = MP_JOINTS['left_hip'], MP_JOINTS['right_hip']

    for t in range(T):
        frame = kps_cam[t].copy()
        conf = frame[:, 2]

        # Khớp có conf thấp xem như không hợp lệ -> đưa về 0
        invalid_mask = conf < min_conf
        frame[invalid_mask, :2] = 0.0

        # Nếu cả frame hầu như không có khớp nào tin cậy
        if np.sum(~invalid_mask) < (3 if model_type == 'yolo' else 5):
            out_cam[t] = 0.0
            continue

        # Tính độ rộng vai và độ dài thân trên hệ tọa độ hiện tại
        ls, rs = frame[ls_idx, :2], frame[rs_idx, :2]
        lh, rh = frame[lh_idx, :2], frame[rh_idx, :2]

        sh_valid = (conf[ls_idx] >= min_conf) and (conf[rs_idx] >= min_conf)
        hip_valid = (conf[lh_idx] >= min_conf) and (conf[rh_idx] >= min_conf)

        sh_dist = np.linalg.norm(ls - rs) if sh_valid else 0.0

        sh_mid = (ls + rs) / 2.0 if sh_valid else (ls if conf[ls_idx] >= min_conf else rs)
        hip_mid = (lh + rh) / 2.0 if hip_valid else (lh if conf[lh_idx] >= min_conf else rh)

        torso_len = 0.0
        if (conf[ls_idx] >= min_conf or conf[rs_idx] >= min_conf) and \
           (conf[lh_idx] >= min_conf or conf[rh_idx] >= min_conf):
            torso_len = np.linalg.norm(sh_mid - hip_mid)

        # Scale bền vững: ưu tiên torso_len hoặc sh_dist
        robust_scale = max(sh_dist, torso_len, 1e-3)

        # Chuẩn hóa lại tỷ lệ và kẹp giá trị
        # Vì phép chia trước đó là x / sh_dist_cũ, nên chia tiếp cho robust_scale
        # sẽ đưa khoảng cách vai hoặc thân về mức ~1.0
        frame[:, :2] = frame[:, :2] / robust_scale
        frame[:, :2] = np.clip(frame[:, :2], -clip_val, clip_val)

        out_cam[t] = frame

    return out_cam


def compute_velocity(kps: np.ndarray, min_conf: float = MIN_KP_CONF) -> np.ndarray:
    """
    Tính vận tốc tức thời giữa 2 frame liên tiếp:
    dx_t = x_t - x_{t-1}, dy_t = y_t - y_{t-1}.
    Nếu frame t hoặc t-1 không hợp lệ -> gán dx = 0, dy = 0.

    Args:
        kps: (T, V, 3) với [x, y, conf]
    Returns:
        vel: (T, V, 2) với [dx, dy]
    """
    T, V, _ = kps.shape
    vel = np.zeros((T, V, 2), dtype=np.float32)

    if T <= 1:
        return vel

    valid_mask = kps[:, :, 2] >= min_conf  # (T, V)

    for t in range(1, T):
        both_valid = valid_mask[t] & valid_mask[t - 1]
        vel[t, both_valid, 0] = kps[t, both_valid, 0] - kps[t - 1, both_valid, 0]
        vel[t, both_valid, 1] = kps[t, both_valid, 1] - kps[t - 1, both_valid, 1]

    # Kẹp vận tốc để tránh bước nhảy bất thường
    vel = np.clip(vel, -3.0, 3.0)
    return vel


def extract_body_level_features(
    kps_cam: np.ndarray,
    model_type: str = 'yolo',
    min_conf: float = MIN_KP_CONF,
) -> np.ndarray:
    """
    Trích xuất 4 đặc trưng hình học cấp cơ thể rất nhạy với hiện tượng ngã:
    1. orientation_angle: Góc nghiêng thân người [-1, 1]
    2. angular_velocity: Tốc độ thay đổi góc nghiêng [-1, 1]
    3. aspect_ratio: Tỉ lệ width/height của bounding box các khớp hợp lệ
    4. vertical_speed: Vận tốc rơi của tâm cơ thể (dy)

    Args:
        kps_cam: (T, n_kp, 3)
    Returns:
        feats: (T, 4)
    """
    T, n_kp, _ = kps_cam.shape
    feats = np.zeros((T, 4), dtype=np.float32)

    if model_type == 'yolo':
        ls_idx, rs_idx = YOLO_JOINTS['left_shoulder'], YOLO_JOINTS['right_shoulder']
        lh_idx, rh_idx = YOLO_JOINTS['left_hip'], YOLO_JOINTS['right_hip']
    else:
        ls_idx, rs_idx = MP_JOINTS['left_shoulder'], MP_JOINTS['right_shoulder']
        lh_idx, rh_idx = MP_JOINTS['left_hip'], MP_JOINTS['right_hip']

    prev_angle = None
    prev_cy = None

    for t in range(T):
        frame = kps_cam[t]
        conf = frame[:, 2]
        valid_idx = conf >= min_conf

        if np.sum(valid_idx) < 3:
            prev_angle = None
            prev_cy = None
            continue

        # 1. Orientation Angle (Trục nối Vai -> Hông)
        sh_ok = (conf[ls_idx] >= min_conf) or (conf[rs_idx] >= min_conf)
        hip_ok = (conf[lh_idx] >= min_conf) or (conf[rh_idx] >= min_conf)

        angle = 0.0
        ang_vel = 0.0
        if sh_ok and hip_ok:
            sh_pt = 0.5 * (frame[ls_idx, :2] + frame[rs_idx, :2])
            hip_pt = 0.5 * (frame[lh_idx, :2] + frame[rh_idx, :2])
            vec = hip_pt - sh_pt  # Hướng từ vai xuống hông
            # atan2(dy, dx) / pi
            angle = float(np.arctan2(vec[1], vec[0]) / np.pi)

            if prev_angle is not None:
                ang_vel = angle - prev_angle
                # Xử lý xoay vòng quanh mốc biên -pi/pi
                if ang_vel > 1.0:
                    ang_vel -= 2.0
                elif ang_vel < -1.0:
                    ang_vel += 2.0
            prev_angle = angle
        else:
            prev_angle = None

        # 2. Aspect Ratio (Width / Height)
        pts = frame[valid_idx, :2]
        w = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
        h = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
        aspect_ratio = float(w / (h + 1e-4))

        # 3. Vertical Centroid Speed
        cy = float(np.mean(pts[:, 1]))
        vert_speed = 0.0
        if prev_cy is not None:
            vert_speed = cy - prev_cy
        prev_cy = cy

        feats[t, 0] = np.clip(angle, -1.0, 1.0)
        feats[t, 1] = np.clip(ang_vel, -1.0, 1.0)
        feats[t, 2] = np.clip(aspect_ratio, 0.0, 5.0)
        feats[t, 3] = np.clip(vert_speed, -2.0, 2.0)

    return feats


def extract_features(
    fused_kps: np.ndarray,
    model_type: str = 'yolo',
    use_fe: bool = True,
    min_conf: float = MIN_KP_CONF,
    clip_val: float = CLIP_COORD_VAL,
) -> np.ndarray:
    """
    HÀM CỐT LÕI (CORE API):
    Nhận vào chuỗi keypoints fused gốc (T, V, 3) (V=34 cho YOLO, V=66 cho MediaPipe).

    - Nếu use_fe=True (Có Feature Engineering):
      Thực hiện chuẩn hóa scale (Scale Rectification), tính vận tốc (dx, dy),
      trích xuất đặc trưng hình học toàn cục cơ thể (Body Geometry).
      Đầu ra (T, F_in): YOLO = 178, MediaPipe = 338.

    - Nếu use_fe=False (Không có Feature Engineering - Baseline):
      Giữ nguyên đặc trưng gốc [x, y, conf] từ file .npy và trải phẳng (flatten).
      Đầu ra (T, F_raw): YOLO = 102, MediaPipe = 198.

    Dùng chung 100% cho:
    - Dataset lúc Train/Validation/Test (hỗ trợ Ablation Study cho Tuấn)
    - FastAPI Engine lúc suy luận Real-time từ RingBuffer (cho Minh)
    """
    T, V, C = fused_kps.shape
    n_kp_per_cam = 17 if model_type == 'yolo' else 33
    assert V == n_kp_per_cam * 2, f"Expected {n_kp_per_cam * 2} joints, got {V}"

    if not use_fe:
        raw_flat = fused_kps[:, :, :3].reshape(T, V * 3).astype(np.float32)
        return np.nan_to_num(raw_flat, nan=0.0, posinf=0.0, neginf=0.0)

    cam1_raw = fused_kps[:, :n_kp_per_cam, :3].copy()
    cam2_raw = fused_kps[:, n_kp_per_cam:, :3].copy()

    # 1. Sửa lỗi scale bùng nổ cho từng camera
    cam1_clean = rectify_single_camera(cam1_raw, model_type=model_type, min_conf=min_conf, clip_val=clip_val)
    cam2_clean = rectify_single_camera(cam2_raw, model_type=model_type, min_conf=min_conf, clip_val=clip_val)
    fused_clean = np.concatenate([cam1_clean, cam2_clean], axis=1)  # (T, V, 3)

    # 2. Vận tốc tức thời (dx, dy)
    vel = compute_velocity(fused_clean, min_conf=min_conf)  # (T, V, 2)

    # Ghép [x, y, dx, dy, conf] cho mỗi khớp -> (T, V, 5)
    joint_feats = np.concatenate([
        fused_clean[:, :, :2],  # x, y
        vel,                    # dx, dy
        fused_clean[:, :, 2:3]  # conf
    ], axis=-1)
    joint_feats_flat = joint_feats.reshape(T, V * 5)  # (T, V*5)

    # 3. Đặc trưng hình học cấp cơ thể từng camera (T, 4) x 2 = (T, 8)
    cam1_body = extract_body_level_features(cam1_clean, model_type=model_type, min_conf=min_conf)
    cam2_body = extract_body_level_features(cam2_clean, model_type=model_type, min_conf=min_conf)
    body_feats = np.concatenate([cam1_body, cam2_body], axis=1)  # (T, 8)

    # 4. Ghép toàn bộ thành feature vector hoàn chỉnh (T, F_in)
    features = np.concatenate([joint_feats_flat, body_feats], axis=1).astype(np.float32)

    # Đảm bảo tuyệt đối không có NaN hoặc Inf
    features = np.nan_to_num(features, nan=0.0, posinf=clip_val, neginf=-clip_val)
    return features


def find_fall_motion_peak(features: np.ndarray, model_type: str = 'yolo', smooth_win: int = 5) -> int:
    """
    Xác định frame xảy ra cú ngã mạnh nhất (t_peak) trong trial 'fall'
    dựa trên năng lượng vận tốc chuyển động đã làm mượt của các khớp.
    """
    T = features.shape[0]
    if T == 0:
        return 0
    n_kp_total = 34 if model_type == 'yolo' else 66
    # Lấy cột dx, dy (index 2, 3 của mỗi cụm 5 cột/khớp) -> shape (T, n_kp_total, 2)
    dx_dy = features[:, :n_kp_total * 5].reshape(T, n_kp_total, 5)[:, :, 2:4]
    speeds = np.linalg.norm(dx_dy, axis=-1).mean(axis=-1)  # (T,)
    if T >= smooth_win:
        kernel = np.ones(smooth_win, dtype=np.float32) / smooth_win
        speeds = np.convolve(speeds, kernel, mode='same')
    return int(np.argmax(speeds))
