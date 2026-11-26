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
    và xóa sạch khớp có độ tự tin thấp về 0 (Vectorized NumPy).

    Args:
        kps_cam: (T, n_kp, 3) gồm [x, y, conf]
        model_type: 'yolo' hoặc 'mediapipe'
        min_conf: ngưỡng tin cậy tối thiểu
        clip_val: ngưỡng kẹp tọa độ [-clip_val, clip_val]
    Returns:
        out_cam: (T, n_kp, 3) sạch scale và tọa độ ổn định
    """
    T, n_kp, _ = kps_cam.shape
    if T == 0:
        return np.zeros_like(kps_cam, dtype=np.float32)

    out_cam = kps_cam.astype(np.float32, copy=True)
    conf = out_cam[:, :, 2]
    valid_kp = conf >= min_conf  # (T, n_kp)

    # Khớp có conf thấp xem như không hợp lệ -> đưa tọa độ (x, y) về 0
    out_cam[:, :, :2] = np.where(valid_kp[..., None], out_cam[:, :, :2], 0.0)

    min_req = 3 if model_type == 'yolo' else 5
    valid_frame = np.sum(valid_kp, axis=1) >= min_req  # (T,)

    if model_type == 'yolo':
        ls_idx, rs_idx = YOLO_JOINTS['left_shoulder'], YOLO_JOINTS['right_shoulder']
        lh_idx, rh_idx = YOLO_JOINTS['left_hip'], YOLO_JOINTS['right_hip']
    else:
        ls_idx, rs_idx = MP_JOINTS['left_shoulder'], MP_JOINTS['right_shoulder']
        lh_idx, rh_idx = MP_JOINTS['left_hip'], MP_JOINTS['right_hip']

    ls, rs = out_cam[:, ls_idx, :2], out_cam[:, rs_idx, :2]  # (T, 2)
    lh, rh = out_cam[:, lh_idx, :2], out_cam[:, rh_idx, :2]  # (T, 2)

    ls_ok, rs_ok = valid_kp[:, ls_idx], valid_kp[:, rs_idx]
    lh_ok, rh_ok = valid_kp[:, lh_idx], valid_kp[:, rh_idx]

    sh_valid = ls_ok & rs_ok
    hip_valid = lh_ok & rh_ok

    sh_dist = np.where(sh_valid, np.linalg.norm(ls - rs, axis=-1), 0.0)

    sh_mid = np.where(
        sh_valid[:, None],
        0.5 * (ls + rs),
        np.where(ls_ok[:, None], ls, rs),
    )
    hip_mid = np.where(
        hip_valid[:, None],
        0.5 * (lh + rh),
        np.where(lh_ok[:, None], lh, rh),
    )

    torso_ok = (ls_ok | rs_ok) & (lh_ok | rh_ok)
    torso_len = np.where(torso_ok, np.linalg.norm(sh_mid - hip_mid, axis=-1), 0.0)

    robust_scale = np.maximum(np.maximum(sh_dist, torso_len), 1e-3).astype(np.float32)  # (T,)

    out_cam[:, :, :2] = np.clip(
        out_cam[:, :, :2] / robust_scale[:, None, None],
        -clip_val,
        clip_val,
    )
    out_cam[:, :, :2] = np.where(valid_kp[..., None], out_cam[:, :, :2], 0.0)
    out_cam[~valid_frame] = 0.0
    return out_cam


def compute_velocity(kps: np.ndarray, min_conf: float = MIN_KP_CONF) -> np.ndarray:
    """
    Tính vận tốc tức thời giữa 2 frame liên tiếp (Vectorized NumPy):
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
    both_valid = valid_mask[1:] & valid_mask[:-1]  # (T-1, V)
    diff = kps[1:, :, :2] - kps[:-1, :, :2]        # (T-1, V, 2)
    vel[1:] = np.where(both_valid[..., None], diff, 0.0)

    # Kẹp vận tốc để tránh bước nhảy bất thường
    vel = np.clip(vel, -3.0, 3.0)
    return vel


def extract_body_level_features(
    kps_cam: np.ndarray,
    model_type: str = 'yolo',
    min_conf: float = MIN_KP_CONF,
) -> np.ndarray:
    """
    Trích xuất 4 đặc trưng hình học cấp cơ thể rất nhạy với hiện tượng ngã (Vectorized NumPy):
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
    if T == 0:
        return feats

    if model_type == 'yolo':
        ls_idx, rs_idx = YOLO_JOINTS['left_shoulder'], YOLO_JOINTS['right_shoulder']
        lh_idx, rh_idx = YOLO_JOINTS['left_hip'], YOLO_JOINTS['right_hip']
    else:
        ls_idx, rs_idx = MP_JOINTS['left_shoulder'], MP_JOINTS['right_shoulder']
        lh_idx, rh_idx = MP_JOINTS['left_hip'], MP_JOINTS['right_hip']

    conf = kps_cam[:, :, 2]
    valid_idx = conf >= min_conf  # (T, n_kp)
    n_valid = np.sum(valid_idx, axis=1)
    valid_frame = n_valid >= 3  # (T,)

    # 1. Orientation Angle & Angular Velocity (Trục nối Vai -> Hông)
    ls, rs = kps_cam[:, ls_idx, :2], kps_cam[:, rs_idx, :2]  # (T, 2)
    lh, rh = kps_cam[:, lh_idx, :2], kps_cam[:, rh_idx, :2]  # (T, 2)

    ls_ok, rs_ok = valid_idx[:, ls_idx], valid_idx[:, rs_idx]
    lh_ok, rh_ok = valid_idx[:, lh_idx], valid_idx[:, rh_idx]

    sh_both = ls_ok & rs_ok
    hip_both = lh_ok & rh_ok
    sh_ok = ls_ok | rs_ok
    hip_ok = lh_ok | rh_ok
    both_ok = valid_frame & sh_ok & hip_ok

    # Nếu cả 2 bên hợp lệ -> lấy trung điểm; nếu chỉ 1 bên hợp lệ -> lấy tọa độ bên hợp lệ
    sh_pt = np.where(
        sh_both[:, None],
        0.5 * (ls + rs),
        np.where(ls_ok[:, None], ls, rs),
    )
    hip_pt = np.where(
        hip_both[:, None],
        0.5 * (lh + rh),
        np.where(lh_ok[:, None], lh, rh),
    )
    vec = hip_pt - sh_pt

    angle = np.where(both_ok, np.arctan2(vec[:, 1], vec[:, 0]) / np.pi, 0.0).astype(np.float32)
    ang_vel = np.zeros(T, dtype=np.float32)
    if T > 1:
        pair_ok = both_ok[1:] & both_ok[:-1]
        d_ang = angle[1:] - angle[:-1]
        d_ang = np.where(d_ang > 1.0, d_ang - 2.0, np.where(d_ang < -1.0, d_ang + 2.0, d_ang))
        ang_vel[1:] = np.where(pair_ok, d_ang, 0.0)

    # 2. Aspect Ratio (Width / Height)
    x_coords = kps_cam[:, :, 0]
    y_coords = kps_cam[:, :, 1]
    x_min = np.min(np.where(valid_idx, x_coords, np.inf), axis=1)
    x_max = np.max(np.where(valid_idx, x_coords, -np.inf), axis=1)
    y_min = np.min(np.where(valid_idx, y_coords, np.inf), axis=1)
    y_max = np.max(np.where(valid_idx, y_coords, -np.inf), axis=1)

    w = np.where(valid_frame, x_max - x_min, 0.0)
    h = np.where(valid_frame, y_max - y_min, 0.0)
    aspect_ratio = np.where(valid_frame, w / (h + 1e-4), 0.0).astype(np.float32)

    # 3. Vertical Centroid Speed
    cy = np.where(
        valid_frame,
        np.sum(np.where(valid_idx, y_coords, 0.0), axis=1) / np.maximum(n_valid, 1),
        0.0,
    ).astype(np.float32)
    vert_speed = np.zeros(T, dtype=np.float32)
    if T > 1:
        vert_speed[1:] = np.where(valid_frame[1:] & valid_frame[:-1], cy[1:] - cy[:-1], 0.0)

    feats[:, 0] = np.clip(angle, -1.0, 1.0)
    feats[:, 1] = np.clip(ang_vel, -1.0, 1.0)
    feats[:, 2] = np.clip(aspect_ratio, 0.0, 5.0)
    feats[:, 3] = np.clip(vert_speed, -2.0, 2.0)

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
