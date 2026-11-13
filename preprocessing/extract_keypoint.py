"""
extract_keypoint.py

Trích xuất keypoints từ UP-Fall dataset, fuse 2 camera (Early Fusion),
chuẩn hóa skeleton và lưu theo cấu trúc bàn giao cho team model LSTM:

keypoints/
├── yolo/
│   ├── metadata_all.csv
│   ├── train/
│   │   ├── metadata_train.csv
│   │   └── sub01_act01_trial01/
│   │       ├── keypoints.npy       # (T, 34, 3) float32
│   │       └── metadata.csv        # T dòng (frame-level metadata)
│   ├── valid/
│   │   ├── metadata_valid.csv
│   │   └── ...
│   └── test/
│       ├── metadata_test.csv
│       └── ...
└── mediapipe/
    ├── metadata_all.csv
    ├── train/ ...
    ├── valid/ ...
    └── test/ ...

Usage:
    python preprocessing/extract_keypoint.py --model yolo
    python preprocessing/extract_keypoint.py --model mediapipe
    python preprocessing/extract_keypoint.py --model both
    python preprocessing/extract_keypoint.py --model both --subjects 1 2
"""

import os
import sys
import gc
import argparse
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm


# ============== SYS PATH SETUP ==============
REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = Path(__file__).resolve().parent
for _p in [str(REPO_ROOT), str(WORKSPACE)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from preprocessing.mediapipe_pose import (
        extract_mediapipe_detections,
        get_model as get_mediapipe_model,
        normalize_mediapipe,
    )
    from preprocessing.yolo_pose import (
        extract_yolo_detections,
        get_model as get_yolo_model,
        normalize_yolo,
    )
    from preprocessing.normalize_skeleton import normalize_fused_sequence
    from preprocessing.pose_sequence import PersonTracker, fix_outliers
except (ImportError, ValueError):
    from mediapipe_pose import (
        extract_mediapipe_detections,
        get_model as get_mediapipe_model,
        normalize_mediapipe,
    )
    from yolo_pose import (
        extract_yolo_detections,
        get_model as get_yolo_model,
        normalize_yolo,
    )
    from normalize_skeleton import normalize_fused_sequence
    from pose_sequence import PersonTracker, fix_outliers

# ============== CONFIG ==============
DATASET_DIR = REPO_ROOT / "UP_fall_dataset"
KEYPOINTS_DIR = REPO_ROOT / "keypoints"
CACHE_DIR = KEYPOINTS_DIR  # Alias giữ tương thích ngược
IMG_EXTS = {'.jpg', '.jpeg', '.png'}

# Tên chi tiết của 11 activity gốc trong UP-Fall
ACTIVITY_NAME_MAP = {
    1:  'fall_using_hands',
    2:  'fall_using_knees',
    3:  'back_fall',
    4:  'side_fall',
    5:  'back_fall_chair',
    6:  'walking',
    7:  'standing',
    8:  'sitting',
    9:  'picking_up',
    10: 'jumping',
    11: 'lying',
}

# 11 activity -> 7 final class
ACTIVITY_MAP = {
    1:  'fall',       # fall_using_hands
    2:  'fall',       # fall_using_knees
    3:  'fall',       # back_fall
    4:  'fall',       # side_fall
    5:  'fall',       # back_fall_chair
    6:  'walking',
    7:  'standing',
    8:  'sitting',
    9:  'picking_up',
    10: 'jumping',
    11: 'lying',
}

CLASSES = [
    'fall', 'walking', 'standing', 'sitting',
    'picking_up', 'jumping', 'lying',
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
SPLITS = ['train', 'valid', 'test']


def get_split(subject_id: int) -> str:
    """Phân chia tập dữ liệu cố định theo Subject ID (1-17)."""
    if 1 <= subject_id <= 12:
        return 'train'
    if 13 <= subject_id <= 15:
        return 'valid'
    if 16 <= subject_id <= 17:
        return 'test'
    return None


# ============== POSE QUALITY & TRACKING ==============

def is_pose_valid(kp: np.ndarray, model_type: str = 'yolo', frame_size: tuple = None) -> bool:
    """
    Kiểm tra xem 1 frame keypoint (n_kp, 3) có hợp lệ ('valid') hay không:
    - Tọa độ hữu hạn và không toàn số 0.
    - Đủ số khớp đạt ngưỡng tự tin (conf >= 0.20): >= 5 khớp với YOLO, >= 8 khớp với MediaPipe.
    - Kích thước cơ thể không bị co cụm bất thường.
    """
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
    min_required_kps = 5 if model_type == 'yolo' else 8
    if int(np.sum(good_kps)) < min_required_kps:
        return False

    pts = xy[good_kps]
    x_min, y_min = np.min(pts, axis=0)
    x_max, y_max = np.max(pts, axis=0)
    span = max(float(x_max - x_min), float(y_max - y_min))

    ref_size = float(min(frame_size)) if frame_size is not None else 224.0
    if span < ref_size * 0.08:
        return False

    if model_type == 'yolo' and len(kp) >= 13:
        sh_valid = (conf[5] >= min_conf_thresh or conf[6] >= min_conf_thresh)
        hip_valid = (conf[11] >= min_conf_thresh or conf[12] >= min_conf_thresh)
        if sh_valid and hip_valid:
            sh_pt = xy[5] if conf[5] >= conf[6] else xy[6]
            hip_pt = xy[11] if conf[11] >= conf[12] else xy[12]
            if float(np.linalg.norm(sh_pt - hip_pt)) < ref_size * 0.03:
                return False
    elif model_type == 'mediapipe' and len(kp) >= 25:
        sh_valid = (conf[11] >= min_conf_thresh or conf[12] >= min_conf_thresh)
        hip_valid = (conf[23] >= min_conf_thresh or conf[24] >= min_conf_thresh)
        if sh_valid and hip_valid:
            sh_pt = xy[11] if conf[11] >= conf[12] else xy[12]
            hip_pt = xy[23] if conf[23] >= conf[24] else xy[24]
            if float(np.linalg.norm(sh_pt - hip_pt)) < ref_size * 0.03:
                return False

    return True


def get_frame_paths(trial_dir: Path):
    """
    Returns: (cam1_paths, cam2_paths)
    Nếu thiếu 1 trong 2 camera thì trả về (None, None).
    """
    cam1_dir = trial_dir / 'Camera1'
    cam2_dir = trial_dir / 'Camera2'

    cam1 = sorted([p for p in cam1_dir.iterdir()
                   if p.suffix.lower() in IMG_EXTS]) if cam1_dir.is_dir() else []
    cam2 = sorted([p for p in cam2_dir.iterdir()
                   if p.suffix.lower() in IMG_EXTS]) if cam2_dir.is_dir() else []

    if not cam1 or not cam2:
        return None, None

    return cam1, cam2


def sequence_from_detections(
    detections_by_frame,
    n_kp,
    frame_size=None,
    interpolate=False,
    exclusion_zones=None,
    relink_max_dist_ratio=0.25,
    max_gap=5,
    model_type=None,
    return_status=False,
):
    """
    Theo dõi người chính qua chuỗi detections và nội suy các khoảng mất dấu ngắn.
    Nếu return_status=True:
        Trả về (kps, status_list, valid_raw_mask, valid_final_mask)
        trong đó status_list[t] thuộc {'valid', 'interpolated', 'invalid'}.
    Nếu return_status=False:
        Trả về kps shape (T, n_kp, 3) (giữ tương thích ngược với visualize_trial.py).
    """
    T = len(detections_by_frame)
    if model_type is None:
        model_type = 'yolo' if n_kp == 17 else 'mediapipe'

    kps_raw = np.zeros((T, n_kp, 3), dtype=np.float32)
    valid_raw_mask = np.zeros(T, dtype=bool)

    tracker = PersonTracker(frame_size=frame_size, exclusion_zones=exclusion_zones)

    target_track_id = None
    last_valid_centroid = None

    diag = None
    if frame_size is not None and frame_size[0] > 0 and frame_size[1] > 0:
        diag = float(np.hypot(frame_size[0], frame_size[1]))

    for t, dets in enumerate(detections_by_frame):
        tracker.update(dets, frame_size=frame_size)

        # 1. Chọn target ở frame đầu tiên có detection
        if target_track_id is None:
            main = tracker.select_main_track(frame_size=frame_size)
            if main is not None:
                target_track_id = main.id

        # 2. Tìm track hiện tại của target
        target = next(
            (track for track in tracker.tracks if track.id == target_track_id),
            None,
        )

        # 3. Re-link nếu target bị mất dấu tạm thời
        if (target is None or not target.matched_this_frame) and last_valid_centroid is not None:
            active_tracks = [tr for tr in tracker.tracks if tr.matched_this_frame]
            if active_tracks:
                candidates = []
                max_relink_dist = (relink_max_dist_ratio * diag) if diag is not None else 80.0
                for tr in active_tracks:
                    if not tracker.can_relink(target_track_id, tr.id):
                        continue
                    dist = float(np.linalg.norm(tr.centroid - last_valid_centroid))
                    if dist <= max_relink_dist:
                        candidates.append((dist, tr))
                if candidates:
                    candidates.sort(key=lambda x: x[0])
                    target = candidates[0][1]
                    target_track_id = target.id

        if target is None or not target.matched_this_frame:
            continue

        kp = np.asarray(target.keypoints, dtype=np.float32)
        if kp.ndim != 2 or kp.shape[0] == 0:
            continue

        n = min(n_kp, kp.shape[0])
        c = min(3, kp.shape[1])
        candidate_kp = np.zeros((n_kp, 3), dtype=np.float32)
        candidate_kp[:n, :c] = kp[:n, :c]

        if is_pose_valid(candidate_kp, model_type=model_type, frame_size=frame_size):
            kps_raw[t] = candidate_kp
            valid_raw_mask[t] = True
            last_valid_centroid = target.centroid.copy()

    kps_final = kps_raw.copy()
    valid_final_mask = valid_raw_mask.copy()
    status_list = ['valid' if v else 'invalid' for v in valid_raw_mask]

    if interpolate:
        kps_fixed = fix_outliers(kps_raw, max_gap=max_gap)
        for t in range(T):
            if is_pose_valid(kps_fixed[t], model_type=model_type, frame_size=frame_size):
                kps_final[t] = kps_fixed[t]
                valid_final_mask[t] = True
                if not valid_raw_mask[t]:
                    status_list[t] = 'interpolated'
            else:
                kps_final[t] = 0.0
                valid_final_mask[t] = False
                status_list[t] = 'invalid'

    if return_status:
        return kps_final, status_list, valid_raw_mask, valid_final_mask

    return kps_final


def fuse_two_cameras(kp_cam1, kp_cam2):
    """
    Early Fusion: ghép keypoint theo axis=1 (song song, cùng timestamp)
    Input:  (T, n_kp, 3) từng camera
    Output: (T, n_kp*2, 3)
    """
    T = min(kp_cam1.shape[0], kp_cam2.shape[0])
    kp_cam1 = kp_cam1[:T]
    kp_cam2 = kp_cam2[:T]
    return np.concatenate([kp_cam1, kp_cam2], axis=1)


def get_frame_size(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    h, w = image.shape[:2]
    return (w, h)


def _frame_mean_conf(kp_frame: np.ndarray, is_valid: bool) -> float:
    """Tính độ tự tin trung bình của 1 frame (n_kp, 3); trả về 0.0 nếu invalid."""
    if not is_valid or kp_frame is None or kp_frame.shape[1] < 3:
        return 0.0
    return round(float(np.mean(kp_frame[:, 2])), 4)


# ============== PROCESS ONE TRIAL ==============

def process_one_trial(
    subject_id: int,
    act_id: int,
    trial_id: int,
    trial_dir: Path,
    model_type: str,
    pose_model=None,
    rot_tta: bool = True,
    batch_size: int = 8,
    max_gap: int = 5,
    device: str = "0",
):
    """
    Xử lý 1 trial:
    - Đọc frames từ 2 camera
    - Trích xuất keypoints + kiểm tra chất lượng từng frame
    - Nội suy các khoảng trống ngắn (<= max_gap)
    - Fuse sớm & chuẩn hóa skeleton
    - Trạo bảng frame_metadata (T dòng) và trial_summary (1 dòng)
    """
    trial_dir = Path(trial_dir)
    cam1_paths, cam2_paths = get_frame_paths(trial_dir)
    if cam1_paths is None or cam2_paths is None:
        return {
            'status': 'skip',
            'reason': 'missing_camera',
            'subject_id': subject_id,
            'act_id': act_id,
            'trial_id': trial_id,
        }

    # Đồng bộ số lượng frame giữa 2 camera
    T = min(len(cam1_paths), len(cam2_paths))
    cam1_paths = cam1_paths[:T]
    cam2_paths = cam2_paths[:T]

    cam1_size = get_frame_size(cam1_paths[0])
    cam2_size = get_frame_size(cam2_paths[0])

    own_model = False
    if model_type == 'yolo':
        if pose_model is None:
            pose_model = get_yolo_model(device=device)
            own_model = True
        det1 = extract_yolo_detections(cam1_paths, pose_model, conf=0.05, rot_tta=rot_tta, batch_size=batch_size, device=device)
        det2 = extract_yolo_detections(cam2_paths, pose_model, conf=0.05, rot_tta=rot_tta, batch_size=batch_size, device=device)
        n_kp = 17
    elif model_type == 'mediapipe':
        if pose_model is None:
            pose_model = get_mediapipe_model()
            own_model = True
        det1 = extract_mediapipe_detections(cam1_paths, pose_model, conf=0.15, rot_tta=rot_tta)
        det2 = extract_mediapipe_detections(cam2_paths, pose_model, conf=0.15, rot_tta=False)
        if own_model:
            pose_model.close()
        n_kp = 33
    else:
        return {
            'status': 'skip',
            'reason': f'unknown_model:{model_type}',
            'subject_id': subject_id,
            'act_id': act_id,
            'trial_id': trial_id,
        }

    kp1, status1, v1_raw, v1_final = sequence_from_detections(
        det1,
        n_kp=n_kp,
        frame_size=cam1_size,
        interpolate=True,
        max_gap=max_gap,
        model_type=model_type,
        return_status=True,
    )
    kp2, status2, v2_raw, v2_final = sequence_from_detections(
        det2,
        n_kp=n_kp,
        frame_size=cam2_size,
        interpolate=True,
        max_gap=max_gap,
        model_type=model_type,
        return_status=True,
    )

    fused_raw = fuse_two_cameras(kp1, kp2)  # (T, n_kp*2, 3)
    fused_norm = normalize_fused_sequence(fused_raw, model_type=model_type, smooth=True)

    activity_name = ACTIVITY_NAME_MAP[act_id]
    class_name = ACTIVITY_MAP[act_id]
    class_idx = CLASS_TO_IDX[class_name]
    is_fall = 1 if act_id in (1, 2, 3, 4, 5) else 0
    split = get_split(subject_id)
    trial_key = f"sub{subject_id:02d}_act{act_id:02d}_trial{trial_id:02d}"

    # Tạo metadata chi tiết T dòng cho từng frame
    frame_rows = []
    c1_confs = []
    c2_confs = []
    for t in range(T):
        c1_val = int(v1_final[t])
        c2_val = int(v2_final[t])
        f_val = int(c1_val == 1 and c2_val == 1)
        c1_conf = _frame_mean_conf(kp1[t], bool(v1_final[t]))
        c2_conf = _frame_mean_conf(kp2[t], bool(v2_final[t]))
        if c1_val:
            c1_confs.append(c1_conf)
        if c2_val:
            c2_confs.append(c2_conf)

        frame_rows.append({
            'frame_idx': t,
            'cam1_frame': cam1_paths[t].name,
            'cam2_frame': cam2_paths[t].name,
            'cam1_status': status1[t],
            'cam2_status': status2[t],
            'cam1_valid': c1_val,
            'cam2_valid': c2_val,
            'fused_valid': f_val,
            'cam1_mean_conf': c1_conf,
            'cam2_mean_conf': c2_conf,
            'subject_id': subject_id,
            'activity_id': act_id,
            'activity_name': activity_name,
            'class_name': class_name,
            'class_idx': class_idx,
            'is_fall': is_fall,
            'trial_id': trial_id,
            'split': split,
        })

    both_final = v1_final & v2_final
    all_valid_confs = c1_confs + c2_confs
    mean_conf = round(float(np.mean(all_valid_confs)), 4) if all_valid_confs else 0.0

    return {
        'status': 'ok',
        'trial_key': trial_key,
        'subject_id': subject_id,
        'act_id': act_id,
        'activity_name': activity_name,
        'trial_id': trial_id,
        'class_name': class_name,
        'class_idx': class_idx,
        'is_fall': is_fall,
        'split': split,
        'model_type': model_type,
        'n_frames': int(T),
        'n_kp_total': int(n_kp * 2),
        'feature_dim': int(n_kp * 2 * 3),
        'cam1_valid_frames': int(v1_final.sum()),
        'cam2_valid_frames': int(v2_final.sum()),
        'fused_valid_frames': int(both_final.sum()),
        'cam1_valid_ratio': round(float(v1_final.mean()), 4) if T > 0 else 0.0,
        'cam2_valid_ratio': round(float(v2_final.mean()), 4) if T > 0 else 0.0,
        'fused_valid_ratio': round(float(both_final.mean()), 4) if T > 0 else 0.0,
        'mean_conf': mean_conf,
        'keypoints': fused_norm.astype(np.float32),
        'frame_metadata': pd.DataFrame(frame_rows),
    }


# ============== MAIN EXTRACTION PIPELINE ==============

def _save_index_csvs(summary_rows, model_root):
    """Helper ghi các file CSV tổng hợp real-time."""
    if not summary_rows:
        return
    df_all = pd.DataFrame(summary_rows)
    all_csv_path = model_root / "metadata_all.csv"
    df_all.to_csv(all_csv_path, index=False)

    for sp in SPLITS:
        df_sp = df_all[df_all['split'] == sp]
        if not df_sp.empty:
            sp_csv_path = model_root / sp / f"metadata_{sp}.csv"
            df_sp.to_csv(sp_csv_path, index=False)


def extract_all(
    model_type: str = 'yolo',
    subjects: list = None,
    max_subjects: int = 17,
    save: bool = True,
    resume: bool = True,
    rot_tta: bool = True,
    batch_size: int = 8,
    device: str = "0",
    mp_model_type: str = 'full',
    output_dir: Path = None,
):
    """
    Quét dataset, trích xuất keypoints cho từng trial và lưu theo cấu trúc:
        keypoints/{model_type}/{split}/{trial_key}/keypoints.npy
        keypoints/{model_type}/{split}/{trial_key}/metadata.csv (T dòng)
        keypoints/{model_type}/{split}/metadata_{split}.csv (1 dòng / trial)
        keypoints/{model_type}/metadata_all.csv (toàn bộ trials của model_type)
    
    Hỗ trợ Resume thông minh: Tự động bỏ qua các trial đã trích xuất thành công trước đó.
    """
    out_root = Path(output_dir) if output_dir is not None else KEYPOINTS_DIR
    subject_list = subjects if subjects is not None else list(range(1, max_subjects + 1))

    print(f"\n{'='*65}")
    print(f"EXTRACT KEYPOINTS | model={model_type} | rot_tta={rot_tta}")
    print(f"Subjects          : {subject_list}")
    print(f"Dataset Dir       : {DATASET_DIR}")
    print(f"Output Dir        : {out_root / model_type}")
    print(f"Device            : {device}")
    print(f"Batch size        : {batch_size}")
    print(f"Resume Mode       : {resume} (skip already processed trials)")
    print(f"{'='*65}\n")

    if not DATASET_DIR.exists():
        print(f"[ERROR] Dataset not found at {DATASET_DIR}")
        return []

    # 1. Tạo danh sách tasks (sort theo số thứ tự s, act_id, trial_id thay vì chuỗi)
    tasks = []
    for s in subject_list:
        sub_dir = DATASET_DIR / f"Subject{s}"
        if not sub_dir.is_dir():
            print(f"[WARN] Missing {sub_dir}")
            continue
        sub_tasks = []
        for act_dir in sub_dir.iterdir():
            if not act_dir.is_dir():
                continue
            try:
                act_id = int(act_dir.name.replace('Activity', ''))
            except ValueError:
                continue
            if act_id not in ACTIVITY_MAP:
                continue
            for trial_dir in act_dir.iterdir():
                if not trial_dir.is_dir():
                    continue
                try:
                    trial_id = int(trial_dir.name.replace('Trial', ''))
                except ValueError:
                    continue
                sub_tasks.append((s, act_id, trial_id, trial_dir))
        sub_tasks.sort(key=lambda x: (x[0], x[1], x[2]))
        tasks.extend(sub_tasks)

    print(f"Total trials in dataset: {len(tasks)}\n")
    if not tasks:
        return []

    # Chuẩn bị thư mục lưu
    model_root = out_root / model_type
    if save:
        for sp in SPLITS:
            (model_root / sp).mkdir(parents=True, exist_ok=True)

    # 2. Khởi tạo pose model 1 lần duy nhất cho toàn bộ các trials
    pose_model = None
    if model_type == 'yolo':
        print("[INFO] Loading YOLO pose model...")
        pose_model = get_yolo_model(device=device)
    elif model_type == 'mediapipe':
        print("[INFO] Loading MediaPipe pose model...")
        mp_task_file = REPO_ROOT / "models" / f"pose_landmarker_{mp_model_type}.task"
        if not mp_task_file.exists():
            mp_task_file = REPO_ROOT / "models" / "pose_landmarker_full.task"
        if not mp_task_file.exists():
            mp_task_file = None
        pose_model = get_mediapipe_model(model_name=mp_task_file) if mp_task_file else get_mediapipe_model()
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    summary_rows = []
    skip_reasons = {}
    ok_count = 0
    resumed_count = 0

    try:
        for (s, act_id, trial_id, trial_dir) in tqdm(tasks, desc=f"Processing [{model_type}]"):
            split = get_split(s)
            trial_key = f"sub{s:02d}_act{act_id:02d}_trial{trial_id:02d}"
            trial_out_dir = model_root / split / trial_key
            npy_path = trial_out_dir / "keypoints.npy"
            meta_path = trial_out_dir / "metadata.csv"

            # --- CHECKPOINT / RESUME ---
            if resume and npy_path.exists() and meta_path.exists() and npy_path.stat().st_size > 0 and meta_path.stat().st_size > 0:
                try:
                    df_meta = pd.read_csv(meta_path)
                    n_frames = len(df_meta)
                    c1_valid = int(df_meta['cam1_valid'].sum()) if 'cam1_valid' in df_meta.columns else 0
                    c2_valid = int(df_meta['cam2_valid'].sum()) if 'cam2_valid' in df_meta.columns else 0
                    f_valid = int(df_meta['fused_valid'].sum()) if 'fused_valid' in df_meta.columns else 0
                    c1_ratio = round(c1_valid / max(1, n_frames), 4)
                    c2_ratio = round(c2_valid / max(1, n_frames), 4)
                    f_ratio = round(f_valid / max(1, n_frames), 4)
                    m_conf = round(float((df_meta.get('cam1_mean_conf', pd.Series([0])).mean() + df_meta.get('cam2_mean_conf', pd.Series([0])).mean()) / 2.0), 4)
                    n_kp = 17 if model_type == 'yolo' else 33

                    summary_rows.append({
                        'trial_key': trial_key,
                        'subject_id': s,
                        'activity_id': act_id,
                        'activity_name': ACTIVITY_NAME_MAP[act_id],
                        'trial_id': trial_id,
                        'class_name': ACTIVITY_MAP[act_id],
                        'class_idx': CLASS_TO_IDX[ACTIVITY_MAP[act_id]],
                        'is_fall': 1 if act_id in (1, 2, 3, 4, 5) else 0,
                        'split': split,
                        'model_type': model_type,
                        'n_frames': n_frames,
                        'n_kp_total': int(n_kp * 2),
                        'feature_dim': int(n_kp * 2 * 3),
                        'cam1_valid_frames': c1_valid,
                        'cam2_valid_frames': c2_valid,
                        'fused_valid_frames': f_valid,
                        'cam1_valid_ratio': c1_ratio,
                        'cam2_valid_ratio': c2_ratio,
                        'fused_valid_ratio': f_ratio,
                        'mean_conf': m_conf,
                        'npy_rel_path': f"{model_type}/{split}/{trial_key}/keypoints.npy",
                        'trial_meta_rel_path': f"{model_type}/{split}/{trial_key}/metadata.csv",
                    })
                    ok_count += 1
                    resumed_count += 1
                    continue
                except Exception:
                    # File bị lỗi -> tiến hành trích xuất lại
                    pass

            # --- TRÍCH XUẤT TRIAL MỚI ---
            res = process_one_trial(
                subject_id=s,
                act_id=act_id,
                trial_id=trial_id,
                trial_dir=trial_dir,
                model_type=model_type,
                pose_model=pose_model,
                rot_tta=rot_tta,
                batch_size=batch_size,
                device=device,
            )

            if res['status'] != 'ok':
                reason = res.get('reason', 'unknown')
                skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                continue

            if save:
                trial_out_dir.mkdir(parents=True, exist_ok=True)
                np.save(npy_path, res['keypoints'])
                res['frame_metadata'].to_csv(meta_path, index=False)

                npy_rel = f"{model_type}/{split}/{trial_key}/keypoints.npy"
                meta_rel = f"{model_type}/{split}/{trial_key}/metadata.csv"

                summary_rows.append({
                    'trial_key': trial_key,
                    'subject_id': res['subject_id'],
                    'activity_id': res['act_id'],
                    'activity_name': res['activity_name'],
                    'trial_id': res['trial_id'],
                    'class_name': res['class_name'],
                    'class_idx': res['class_idx'],
                    'is_fall': res['is_fall'],
                    'split': split,
                    'model_type': model_type,
                    'n_frames': res['n_frames'],
                    'n_kp_total': res['n_kp_total'],
                    'feature_dim': res['feature_dim'],
                    'cam1_valid_frames': res['cam1_valid_frames'],
                    'cam2_valid_frames': res['cam2_valid_frames'],
                    'fused_valid_frames': res['fused_valid_frames'],
                    'cam1_valid_ratio': res['cam1_valid_ratio'],
                    'cam2_valid_ratio': res['cam2_valid_ratio'],
                    'fused_valid_ratio': res['fused_valid_ratio'],
                    'mean_conf': res['mean_conf'],
                    'npy_rel_path': npy_rel,
                    'trial_meta_rel_path': meta_rel,
                })
                ok_count += 1

                # Cập nhật real-time file CSV tổng hợp sau mỗi 5 trials (không lo mất công sức khi crash)
                if ok_count % 5 == 0:
                    _save_index_csvs(summary_rows, model_root)

            # Giải phóng RAM & VRAM ngay lập tức sau từng trial
            del res
            gc.collect()

    finally:
        if model_type == 'mediapipe' and pose_model is not None:
            pose_model.close()

    skip_count = len(tasks) - ok_count
    print(f"\n[STATS] TOTAL: {len(tasks)} | OK: {ok_count} (Resumed: {resumed_count}, Newly Extracted: {ok_count - resumed_count}) | SKIP: {skip_count}")
    if skip_reasons:
        print(f"        Skip reasons: {skip_reasons}")

    if save and summary_rows:
        _save_index_csvs(summary_rows, model_root)
        df_all = pd.DataFrame(summary_rows)
        all_csv_path = model_root / "metadata_all.csv"

        print(f"\n[SAVED] {ok_count} trial folders in {model_root}")
        print(f"[INDEX] Master CSV: {all_csv_path}")
        print(f"\nClass distribution:")
        print(df_all['class_name'].value_counts().to_string())
        print(f"\nSplit distribution:")
        print(df_all['split'].value_counts().to_string())
        print(f"\nAverage Fused Valid Ratio: {df_all['fused_valid_ratio'].mean() * 100:.2f}%")

    return summary_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract keypoints and frame-level metadata from UP-Fall dataset"
    )
    parser.add_argument(
        '--model',
        type=str,
        default='yolo',
        choices=['yolo', 'mediapipe', 'both'],
        help='Pose model to use (yolo, mediapipe, or both)',
    )
    parser.add_argument(
        '--subjects',
        type=int,
        nargs='+',
        default=None,
        help='Specific subject IDs to process (e.g. --subjects 1 2). Overrides --max_subjects.',
    )
    parser.add_argument(
        '--max_subjects',
        type=int,
        default=17,
        help='Max subject ID to process (1..max_subjects) when --subjects is not set',
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help='Batch size for YOLO inference on GPU (default: 8)',
    )
    parser.add_argument(
        '--device',
        type=str,
        default='0',
        help="Device to run YOLO: '0' (GPU), 'cpu', etc. Defaults to '0' (GPU)",
    )
    parser.add_argument(
        '--mp_model',
        type=str,
        default='full',
        choices=['lite', 'full', 'heavy'],
        help="MediaPipe model variant: 'full' (recommended: 4x faster than heavy), 'lite' (fastest), 'heavy'",
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Custom output root directory (default: <repo>/keypoints)',
    )
    parser.add_argument(
        '--no_rot_tta',
        action='store_true',
        help='Disable Rotation Test-Time Augmentation',
    )
    parser.add_argument(
        '--no_resume',
        action='store_true',
        help='Do not resume from existing keypoints.npy / metadata.csv files; overwrite all',
    )
    args = parser.parse_args()

    use_rot_tta = not args.no_rot_tta
    resume_mode = not args.no_resume
    out_dir = Path(args.output_dir) if args.output_dir else KEYPOINTS_DIR

    if args.model == 'both':
        extract_all(
            model_type='yolo',
            subjects=args.subjects,
            max_subjects=args.max_subjects,
            save=True,
            resume=resume_mode,
            rot_tta=use_rot_tta,
            batch_size=args.batch_size,
            device=args.device,
            output_dir=out_dir,
        )
        extract_all(
            model_type='mediapipe',
            subjects=args.subjects,
            max_subjects=args.max_subjects,
            save=True,
            resume=resume_mode,
            rot_tta=use_rot_tta,
            batch_size=args.batch_size,
            mp_model_type=args.mp_model,
            output_dir=out_dir,
        )
    else:
        extract_all(
            model_type=args.model,
            subjects=args.subjects,
            max_subjects=args.max_subjects,
            save=True,
            resume=resume_mode,
            rot_tta=use_rot_tta,
            batch_size=args.batch_size,
            device=args.device,
            mp_model_type=args.mp_model,
            output_dir=out_dir,
        )
