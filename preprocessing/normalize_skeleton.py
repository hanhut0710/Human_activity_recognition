import numpy as np
from scipy.ndimage import uniform_filter1d

CONF_THRESHOLD = 0.3
SMOOTH_WINDOW = 5  # frames


# Index mapping cho từng model
YOLO_INDICES = {
    'left_hip': 11, 'right_hip': 12,
    'left_shoulder': 5, 'right_shoulder': 6,
}
MP_INDICES = {
    'left_hip': 23, 'right_hip': 24,
    'left_shoulder': 11, 'right_shoulder': 12,
}


def normalize_skeleton(
    keypoints,
    left_hip_idx: int,
    right_hip_idx: int,
    left_shoulder_idx: int,
    right_shoulder_idx: int,
) -> np.ndarray:
    """
    Normalize skeleton ve goc pelvis + scale theo khoang cach 2 vai.

    Ho tro 2 input:
        - (n_kp, 3)   : 1 frame    -> tra ve (n_kp, 3)
        - (T, n_kp, 3): sequence  -> tra ve (T, n_kp, 3)
    """
    kp = np.asarray(keypoints, dtype=np.float32)

    if kp.ndim == 2:
        return normalize_single_frame(
            kp, left_hip_idx, right_hip_idx, left_shoulder_idx, right_shoulder_idx
        )

    if kp.ndim == 3:
        out = np.zeros_like(kp)
        for t in range(kp.shape[0]):
            out[t] = normalize_single_frame(
                kp[t], left_hip_idx, right_hip_idx, left_shoulder_idx, right_shoulder_idx
            )
        return out

    raise ValueError(
        f"keypoints must be (n_kp, 3) or (T, n_kp, 3), got {kp.shape}"
    )


def get_root(keypoints, lh_idx, rh_idx, ls_idx, rs_idx):
    """
    Tính root (pelvis) với fallback nếu hip invalid.
    keypoints: (n_kp, 3) - 1 frame
    Returns: (2,) array [x, y]
    """
    lh = keypoints[lh_idx, :2]
    rh = keypoints[rh_idx, :2]
    lh_c = keypoints[lh_idx, 2]
    rh_c = keypoints[rh_idx, 2]
    
    if lh_c < CONF_THRESHOLD and rh_c < CONF_THRESHOLD:
        # Cả 2 hip invalid → fallback shoulder midpoint
        ls = keypoints[ls_idx, :2]
        rs = keypoints[rs_idx, :2]
        return (ls + rs) / 2.0
    
    if lh_c < CONF_THRESHOLD:
        return rh
    if rh_c < CONF_THRESHOLD:
        return lh
    
    return (lh + rh) / 2.0


def get_scale(keypoints, ls_idx, rs_idx):
    """
    Tính body scale = khoảng cách 2 vai.
    keypoints: (n_kp, 3)
    Returns: scalar
    """
    ls = keypoints[ls_idx, :2]
    rs = keypoints[rs_idx, :2]
    scale = np.linalg.norm(ls - rs)
    return max(scale, 1e-6)


def _is_frame_valid(keypoints: np.ndarray) -> bool:
    """Kiểm tra frame có tọa độ hợp lệ (khác 0 và hữu hạn) hay không."""
    if keypoints is None or keypoints.ndim != 2 or keypoints.shape[1] < 2:
        return False
    xy = keypoints[:, :2]
    if not np.isfinite(xy).all():
        return False
    return float(np.abs(xy).sum()) > 1e-4


def normalize_single_frame(keypoints, lh_idx, rh_idx, ls_idx, rs_idx):
    """
    Normalize 1 frame skeleton.
    keypoints: (n_kp, 3) với [x, y, conf]
    Returns: (n_kp, 3) đã normalize x, y. Nếu frame rỗng/invalid thì trả về zeros.
    """
    if not _is_frame_valid(keypoints):
        return np.zeros_like(keypoints, dtype=np.float32)

    kp = np.nan_to_num(keypoints.copy(), nan=0.0).astype(np.float32)
    root = get_root(kp, lh_idx, rh_idx, ls_idx, rs_idx)
    kp[:, :2] -= root
    
    scale = get_scale(kp, ls_idx, rs_idx)
    kp[:, :2] /= scale
    return kp


def normalize_sequence(seq, indices, smooth=True):
    """
    Normalize cả sequence, bảo toàn zeros cho các frame bị mất người (invalid).
    seq: (T, n_kp, 3)
    indices: dict với left_hip, right_hip, left_shoulder, right_shoulder
    Returns: (T, n_kp, 3) đã normalize
    """
    seq = np.nan_to_num(np.asarray(seq, dtype=np.float32), nan=0.0)
    T, n_kp, _ = seq.shape
    normalized = np.zeros_like(seq, dtype=np.float32)
    
    # Lưu root trajectory và trạng thái valid của từng frame
    roots = np.zeros((T, 2), dtype=np.float32)
    valid_mask = np.zeros(T, dtype=bool)
    
    lh_idx = indices['left_hip']
    rh_idx = indices['right_hip']
    ls_idx = indices['left_shoulder']
    rs_idx = indices['right_shoulder']
    
    for t in range(T):
        kp = seq[t]
        if _is_frame_valid(kp):
            valid_mask[t] = True
            normalized[t] = normalize_single_frame(kp, lh_idx, rh_idx, ls_idx, rs_idx)
            roots[t] = get_root(kp, lh_idx, rh_idx, ls_idx, rs_idx)
    
    # Smooth root trên các frame hợp lệ rồi normalize lại (không làm bẩn frame invalid)
    if smooth and T > SMOOTH_WINDOW and np.any(valid_mask):
        valid_indices = np.where(valid_mask)[0]
        roots_interp = roots.copy()
        for dim in range(2):
            roots_interp[:, dim] = np.interp(
                np.arange(T),
                valid_indices,
                roots[valid_indices, dim],
            )
        smooth_roots = uniform_filter1d(roots_interp, size=SMOOTH_WINDOW, axis=0)
        for t in valid_indices:
            kp = seq[t].copy()
            scale = get_scale(kp, ls_idx, rs_idx)
            kp[:, :2] = (kp[:, :2] - smooth_roots[t]) / scale
            kp[:, 2] = seq[t, :, 2]  # giữ confidence gốc
            normalized[t] = kp
    
    return normalized


def normalize_fused_sequence(fused_seq, model_type='yolo', smooth=True):
    """
    Normalize fused 2-camera sequence.
    fused_seq: (T, n_kp*2, 3)
    Returns: (T, n_kp*2, 3) đã normalize
    """
    n_kp_per_cam = 17 if model_type == 'yolo' else 33
    indices = YOLO_INDICES if model_type == 'yolo' else MP_INDICES
    
    cam1 = fused_seq[:, :n_kp_per_cam, :]
    cam2 = fused_seq[:, n_kp_per_cam:, :]
    
    cam1_norm = normalize_sequence(cam1, indices, smooth=smooth)
    cam2_norm = normalize_sequence(cam2, indices, smooth=smooth)
    
    return np.concatenate([cam1_norm, cam2_norm], axis=1)