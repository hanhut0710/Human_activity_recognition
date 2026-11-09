"""
extract_keypoints.py

Trích xuất keypoints từ UP-Fall dataset, fuse 2 camera (Early Fusion),
lưu vào file .npy theo từng trial.

Usage:
    python extract_keypoints.py --model yolo
    python extract_keypoints.py --model mediapipe
    python extract_keypoints.py --model both
"""

import os
import sys
import argparse
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
try:
    from .mediapipe_pose import extract_mediapipe_detections, get_model as get_mediapipe_model, normalize_mediapipe
    from .yolo_pose import extract_yolo_detections, get_model as get_yolo_model, normalize_yolo
    from .normalize_skeleton import normalize_fused_sequence
    from .pose_sequence import PersonTracker, fix_outliers
except ImportError:  # chạy trực tiếp: python preprocessing/extract_keypoint.py
    from mediapipe_pose import extract_mediapipe_detections, get_model as get_mediapipe_model, normalize_mediapipe
    from yolo_pose import extract_yolo_detections, get_model as get_yolo_model, normalize_yolo
    from normalize_skeleton import normalize_fused_sequence
    from pose_sequence import PersonTracker, fix_outliers

# ============== CONFIG ==============
# Script nằm ở <repo>/preprocessing/ nhưng dataset & cache nằm ở <repo>/
REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = Path(__file__).resolve().parent
DATASET_DIR = REPO_ROOT / "UP_fall_dataset"
CACHE_DIR = REPO_ROOT / "keypoints_cache"
IMG_EXTS = {'.jpg', '.jpeg', '.png'}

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

CLASSES = ['fall', 'walking', 'standing', 'sitting',
           'picking_up', 'jumping', 'lying']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Subject split
def get_split(subject_id: int) -> str:
    if 1 <= subject_id <= 12: return 'train'
    if 13 <= subject_id <= 15: return 'val'
    if 16 <= subject_id <= 17: return 'test'
    return None
    
# ============== CAMERA FUSION ==============

def get_frame_paths(trial_dir: Path):
    """
    Returns: (cam1_paths, cam2_paths)
    - Nếu cả 2 tồn tại → trả về cả 2
    - Nếu chỉ 1 tồn tại → trả về list đó + None
    - Nếu không có → (None, None) → bỏ qua
    """
    cam1_dir = trial_dir / 'Camera1'
    cam2_dir = trial_dir / 'Camera2'

    cam1 = sorted([p for p in cam1_dir.iterdir() 
                   if p.suffix.lower() in IMG_EXTS]) if cam1_dir.is_dir() else []
    cam2 = sorted([p for p in cam2_dir.iterdir() 
                   if p.suffix.lower() in IMG_EXTS]) if cam2_dir.is_dir() else []

    cam1 = cam1 if cam1 else None
    cam2 = cam2 if cam2 else None

    # Theo yêu cầu: nếu không đủ 2 camera → bỏ qua
    if cam1 is None or cam2 is None:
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
):
    T = len(detections_by_frame)

    kps = np.zeros((T, n_kp, 3), dtype=np.float32)

    tracker = PersonTracker(frame_size=frame_size, exclusion_zones=exclusion_zones)

    # ID của người mục tiêu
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
            (
                track for track in tracker.tracks
                if track.id == target_track_id
            ),
            None
        )

        # 3. Re-link: nếu target bị mất (bị xoá do misses hoặc chưa match frame này)
        # và đã từng có vị trí hợp lệ trước đó -> tìm track active gần vị trí cuối cùng nhất
        if (target is None or not target.matched_this_frame) and last_valid_centroid is not None:
            active_tracks = [tr for tr in tracker.tracks if tr.matched_this_frame]
            if active_tracks:
                candidates = []
                max_relink_dist = (relink_max_dist_ratio * diag) if diag is not None else 80.0
                for tr in active_tracks:
                    # Không bao giờ re-link sang track đã từng đồng thời xuất hiện (co-existed)
                    # với target vì đó là người khác trong phòng
                    if not tracker.can_relink(target_track_id, tr.id):
                        continue
                    dist = float(np.linalg.norm(tr.centroid - last_valid_centroid))
                    if dist <= max_relink_dist:
                        candidates.append((dist, tr))
                if candidates:
                    candidates.sort(key=lambda x: x[0])
                    target = candidates[0][1]
                    target_track_id = target.id

        if target is None:
            continue

        # Nếu track không được match ở frame hiện tại,
        # không sử dụng keypoints cũ
        if not target.matched_this_frame:
            continue

        kp = np.asarray(target.keypoints, dtype=np.float32)

        if kp.ndim != 2 or kp.shape[0] == 0:
            continue

        n = min(n_kp, kp.shape[0])
        c = min(3, kp.shape[1])

        kps[t, :n, :c] = kp[:n, :c]
        last_valid_centroid = target.centroid.copy()

    if interpolate:
        kps = fix_outliers(kps, max_gap=max_gap)

    return kps


def fuse_two_cameras(kp_cam1, kp_cam2):
    """
    Early Fusion: ghép keypoint theo axis=1 (song song, cùng timestamp)
    Input:  (T, n_kp, 3) từng camera
    Output: (T, n_kp*2, 3)
    """
    # Đảm bảo cùng số frame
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

# ============== PROCESS ONE TRIAL ==============

def process_one_trial(args):
    """
    Xử lý 1 trial:
    - Đọc frames từ 2 camera
    - Trích xuất keypoints
    - Fuse sớm
    - Trả về dict với metadata + keypoints array
    """
    if len(args) >= 6:
        (subject_id, act_id, trial_id, trial_dir_str, model_type, rot_tta) = args[:6]
    else:
        (subject_id, act_id, trial_id, trial_dir_str, model_type) = args[:5]
        rot_tta = True
    trial_dir = Path(trial_dir_str)

    cam1_paths, cam2_paths = get_frame_paths(trial_dir)
    if cam1_paths is None or cam2_paths is None:
        return {'status': 'skip', 'reason': 'missing_camera',
                'subject_id': subject_id, 'act_id': act_id, 'trial_id': trial_id}

    # Cùng số frame thì mới fuse đúng
    T = min(len(cam1_paths), len(cam2_paths))
    cam1_paths = cam1_paths[:T]
    cam2_paths = cam2_paths[:T]

    cam1_size = get_frame_size(cam1_paths[0])
    cam2_size = get_frame_size(cam2_paths[0])

    # Model sẽ được load riêng trong từng worker
    # - YOLO: bật fallback rot_tta cho cả Cam1 và Cam2 (đã tự bỏ qua người quan sát ở góc nền Cam2)
    # - MediaPipe: chỉ bật fallback rot_tta cho Cam1; Cam2 luôn tắt rot_tta (False) để tránh co cụm skeleton
    if model_type == 'yolo':
        model = get_yolo_model()
        det1 = extract_yolo_detections(cam1_paths, model, rot_tta=rot_tta)
        det2 = extract_yolo_detections(cam2_paths, model, rot_tta=rot_tta)
        n_kp = 17
    elif model_type == 'mediapipe':
        pose = get_mediapipe_model()
        det1 = extract_mediapipe_detections(cam1_paths, pose, rot_tta=rot_tta)
        det2 = extract_mediapipe_detections(cam2_paths, pose, rot_tta=False)
        pose.close()
        n_kp = 33
    else:
        return {'status': 'skip', 'reason': f'unknown_model:{model_type}',
                'subject_id': subject_id, 'act_id': act_id, 'trial_id': trial_id}

    kp1 = sequence_from_detections(det1, n_kp=n_kp, frame_size=cam1_size, interpolate=True)
    kp2 = sequence_from_detections(det2, n_kp=n_kp, frame_size=cam2_size, interpolate=True)
    fused = fuse_two_cameras(kp1, kp2)  # (T, n_kp*2, 3)

    # Normalize tung camera rieng (root pelvis + scale theo vai)
    fused = normalize_fused_sequence(fused, model_type=model_type, smooth=True)

    class_name = ACTIVITY_MAP[act_id]
    class_idx = CLASS_TO_IDX[class_name]

    return {
        'status': 'ok',
        'subject_id': subject_id,
        'act_id': act_id,
        'trial_id': trial_id,
        'class_name': class_name,
        'class_idx': class_idx,
        'split': get_split(subject_id),
        'n_frames': int(fused.shape[0]),
        'keypoints': fused,
    }


# ============== MAIN ==============

def extract_all(model_type='yolo', max_subjects=17, save=True, rot_tta=True):
    """
    Quét toàn bộ dataset và trích xuất keypoints.
    """
    print(f"\n{'='*60}")
    print(f"Extract keypoints: model={model_type}, rot_tta={rot_tta}")
    print(f"Dataset: {DATASET_DIR}")
    print(f"{'='*60}\n")

    if not DATASET_DIR.exists():
        print(f"[ERROR] Dataset not found at {DATASET_DIR}")
        return

    # Tạo task list
    tasks = []
    for s in range(1, max_subjects + 1):
        sub_dir = DATASET_DIR / f"Subject{s}"
        if not sub_dir.is_dir():
            print(f"[WARN] Missing {sub_dir}")
            continue
        for act_dir in sorted(sub_dir.iterdir()):
            if not act_dir.is_dir():
                continue
            try:
                act_id = int(act_dir.name.replace('Activity', ''))
            except ValueError:
                continue
            if act_id not in ACTIVITY_MAP:
                continue
            for trial_dir in sorted(act_dir.iterdir()):
                if not trial_dir.is_dir():
                    continue
                try:
                    trial_id = int(trial_dir.name.replace('Trial', ''))
                except ValueError:
                    continue
                tasks.append((s, act_id, trial_id, str(trial_dir), model_type, rot_tta))

    print(f"Total trials to process: {len(tasks)}\n")

    # Xử lý tuần tự (đơn giản, dễ debug, đủ nhanh với ~550 trials)
    results = []
    for task in tqdm(tasks, desc="Processing trials"):
        result = process_one_trial(task)
        results.append(result)

    # Tổng hợp
    ok = [r for r in results if r['status'] == 'ok']
    skip = [r for r in results if r['status'] == 'skip']
    print(f"\n[STATS] OK: {len(ok)}, SKIP: {len(skip)}")
    if skip:
        skip_reasons = {}
        for s in skip:
            r = s['reason']
            skip_reasons[r] = skip_reasons.get(r, 0) + 1
        print(f"        Skip reasons: {skip_reasons}")

    if not save or len(ok) == 0:
        return results

    # Lưu files
    cache_root = CACHE_DIR / model_type
    for split in ['train', 'val', 'test']:
        (cache_root / split).mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    index_rows = []
    for r in tqdm(ok, desc="Saving .npy files"):
        sub = r['subject_id']
        act = r['act_id']
        trial = r['trial_id']
        split = r['split']
        fname = f"sub{sub:02d}_act{act}_trial{trial}_cam12.npy"
        out_path = cache_root / split / fname
        np.save(out_path, r['keypoints'].astype(np.float32))

        index_rows.append({
            'filename': fname,
            'subject_id': sub,
            'activity_id': act,
            'class_name': r['class_name'],
            'class_idx': r['class_idx'],
            'trial_id': trial,
            'n_frames': r['n_frames'],
            'split': split,
            'keypoints_shape': f"{r['keypoints'].shape}",
        })

    # Lưu index CSV
    df = pd.DataFrame(index_rows)
    index_csv = CACHE_DIR / f"{model_type}_index.csv"
    df.to_csv(index_csv, index=False)

    print(f"\n[SAVED] {len(ok)} files to {cache_root}")
    print(f"[INDEX] {index_csv}")
    print(f"\nClass distribution:")
    print(df['class_name'].value_counts().to_string())
    print(f"\nSplit distribution:")
    print(df['split'].value_counts().to_string())

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract keypoints from UP-Fall dataset"
    )
    parser.add_argument('--model', type=str, default='yolo',
                        choices=['yolo', 'mediapipe', 'both'],
                        help='Pose model to use')
    parser.add_argument('--max_subjects', type=int, default=17,
                        help='Max subject ID to process')
    parser.add_argument('--no_rot_tta', action='store_true',
                        help='Disable Rotation Test-Time Augmentation')
    args = parser.parse_args()

    use_rot_tta = not args.no_rot_tta

    if args.model == 'both':
        extract_all(model_type='yolo', max_subjects=args.max_subjects, rot_tta=use_rot_tta)
        extract_all(model_type='mediapipe', max_subjects=args.max_subjects, rot_tta=use_rot_tta)
    else:
        extract_all(model_type=args.model, max_subjects=args.max_subjects, rot_tta=use_rot_tta)
