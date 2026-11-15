"""
evaluate_keypoint_quality.py

Script đánh giá chất lượng keypoint và thống kê frame Valid / Invalid.
- Hỗ trợ đánh dấu nhãn: 'valid' vs 'invalid'.
- Frame Invalid sẽ được gán np.nan thay vì (0, 0).
- Thống kê chi tiết theo Model, Subject, Activity, Camera.
- Xuất báo cáo tóm tắt ra console và file CSV.
"""

import os
import sys
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from preprocessing.yolo_pose import get_model as get_yolo_model, extract_yolo_detections
from preprocessing.mediapipe_pose import get_model as get_mp_model, extract_mediapipe_detections
from preprocessing.extract_keypoint import (
    get_frame_paths,
    get_frame_size,
    ACTIVITY_MAP,
)
from preprocessing.pose_sequence import PersonTracker, fix_outliers


def is_pose_valid(kp: np.ndarray, model_type: str = 'yolo', frame_size: tuple = None) -> bool:
    """
    Kiểm tra xem 1 frame keypoint (n_kp, 3) có 'valid' (hợp lệ) hay không:
    - Không được toàn số 0 hoặc NaN.
    - Đủ số khớp tin cậy (conf >= 0.20): ít nhất 5 khớp với YOLO, 8 khớp với MP.
    - Không bị co cụm (span cơ thể hoặc khoảng cách vai-hông/hông-cổ chân không teo tóp).
    """
    if kp is None:
        return False
    
    # Kiểm tra finite & non-zero
    xy = kp[:, :2]
    conf = kp[:, 2] if kp.shape[1] >= 3 else np.ones(len(kp))
    
    if np.isnan(xy).any() or not np.isfinite(xy).all():
        return False
    if np.abs(xy).sum() <= 1e-4:
        return False

    # 1. Số lượng keypoint có confidence đủ cao
    min_conf_thresh = 0.20
    good_kps = conf >= min_conf_thresh
    min_required_kps = 5 if model_type == 'yolo' else 8
    if np.sum(good_kps) < min_required_kps:
        return False

    # 2. Kiểm tra kích thước bounding box / sải cơ thể
    pts = xy[good_kps]
    x_min, y_min = np.min(pts, axis=0)
    x_max, y_max = np.max(pts, axis=0)
    bw = x_max - x_min
    bh = y_max - y_min
    span = max(bw, bh)

    ref_size = min(frame_size) if frame_size is not None else 224.0
    # Kích thước cơ thể tối thiểu (tránh co cụm thành 1 đốm nhỏ)
    if span < ref_size * 0.08:
        return False

    # 3. Kiểm tra giải phẫu vai - hông nếu có
    if model_type == 'yolo':
        # YOLO: 5=L_shoulder, 6=R_shoulder, 11=L_hip, 12=R_hip
        sh_valid = (conf[5] >= min_conf_thresh or conf[6] >= min_conf_thresh)
        hip_valid = (conf[11] >= min_conf_thresh or conf[12] >= min_conf_thresh)
        if sh_valid and hip_valid:
            sh_pt = xy[5] if conf[5] >= conf[6] else xy[6]
            hip_pt = xy[11] if conf[11] >= conf[12] else xy[12]
            torso_len = np.linalg.norm(sh_pt - hip_pt)
            if torso_len < ref_size * 0.03:  # Thân bị ép dẹp thành 1 điểm
                return False
    else:
        # MP: 11=L_shoulder, 12=R_shoulder, 23=L_hip, 24=R_hip
        sh_valid = (conf[11] >= min_conf_thresh or conf[12] >= min_conf_thresh)
        hip_valid = (conf[23] >= min_conf_thresh or conf[24] >= min_conf_thresh)
        if sh_valid and hip_valid:
            sh_pt = xy[11] if conf[11] >= conf[12] else xy[12]
            hip_pt = xy[23] if conf[23] >= conf[24] else xy[24]
            torso_len = np.linalg.norm(sh_pt - hip_pt)
            if torso_len < ref_size * 0.03:
                return False

    return True


def track_and_label_sequence(
    detections_by_frame,
    n_kp: int,
    model_type: str,
    frame_size: tuple = None,
    interpolate: bool = True,
    exclusion_zones: list = None,
    relink_max_dist_ratio: float = 0.25,
    max_gap: int = 5,
):
    """
    Theo dõi người chính và gán nhãn valid/invalid.
    Frame invalid sẽ được gán np.nan.
    
    Returns:
        kps_raw: (T, n_kp, 3) với np.nan ở các frame invalid (trước interpolate)
        kps_interp: (T, n_kp, 3) sau khi nội suy các đoạn missing ngắn (nếu interpolate=True)
        valid_mask_raw: (T,) bool
        valid_mask_interp: (T,) bool
    """
    T = len(detections_by_frame)
    kps_raw = np.full((T, n_kp, 3), np.nan, dtype=np.float32)

    tracker = PersonTracker(frame_size=frame_size, exclusion_zones=exclusion_zones)
    target_track_id = None
    last_valid_centroid = None

    diag = float(np.hypot(frame_size[0], frame_size[1])) if frame_size else None

    for t, dets in enumerate(detections_by_frame):
        tracker.update(dets, frame_size=frame_size)

        if target_track_id is None:
            main = tracker.select_main_track(frame_size=frame_size)
            if main is not None:
                target_track_id = main.id

        target = next((tr for tr in tracker.tracks if tr.id == target_track_id), None)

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

        kp_candidate = np.asarray(target.keypoints, dtype=np.float32)
        if kp_candidate.ndim == 2 and kp_candidate.shape[0] >= n_kp:
            # Kiểm tra chất lượng frame
            if is_pose_valid(kp_candidate[:n_kp], model_type=model_type, frame_size=frame_size):
                kps_raw[t] = kp_candidate[:n_kp, :3]
                last_valid_centroid = target.centroid.copy()

    valid_mask_raw = ~np.isnan(kps_raw[:, :, 0]).any(axis=1)

    kps_interp = kps_raw.copy()
    valid_mask_interp = valid_mask_raw.copy()

    if interpolate:
        # Chuyển nan thành zero tạm thời để đưa vào fix_outliers
        kps_temp = np.nan_to_num(kps_raw, nan=0.0)
        # Missing mask chính là ~valid_mask_raw
        kps_fixed = fix_outliers(kps_temp, max_gap=max_gap)
        # Những frame sau fix_outliers có tọa độ khác 0 và hợp lệ
        for t in range(T):
            if not valid_mask_raw[t]:
                fixed_pose = kps_fixed[t]
                if is_pose_valid(fixed_pose, model_type=model_type, frame_size=frame_size):
                    kps_interp[t] = fixed_pose
                    valid_mask_interp[t] = True

    return kps_raw, kps_interp, valid_mask_raw, valid_mask_interp


def evaluate_trials(
    dataset_dir: Path,
    subjects: list = [1, 2],
    models: list = ['yolo', 'mediapipe'],
    output_dir: Path = None,
):
    records = []
    
    # Khởi tạo model khi cần
    loaded_models = {}
    if 'yolo' in models:
        print("[INFO] Loading YOLO pose model...")
        loaded_models['yolo'] = get_yolo_model()
    if 'mediapipe' in models:
        print("[INFO] Loading MediaPipe pose model...")
        # Sử dụng bản full để cân bằng tốc độ CPU (nhẹ hơn bản heavy đáng kể)
        model_full = REPO_ROOT / "models" / "pose_landmarker_full.task"
        if model_full.exists():
            loaded_models['mediapipe'] = get_mp_model(model_name=model_full)
        else:
            loaded_models['mediapipe'] = get_mp_model()

    print(f"\n==================================================")
    print(f"BẮT ĐẦU ĐÁNH GIÁ CHẤT LƯỢNG KEYPOINT")
    print(f"Subjects: {subjects}")
    print(f"Models: {models}")
    print(f"==================================================\n")

    for s in subjects:
        sub_dir = dataset_dir / f"Subject{s}"
        if not sub_dir.is_dir():
            print(f"[WARN] Không tìm thấy thư mục {sub_dir}")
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

                cam1_paths, cam2_paths = get_frame_paths(trial_dir)
                if cam1_paths is None or cam2_paths is None:
                    continue

                T = min(len(cam1_paths), len(cam2_paths))
                cam1_paths = cam1_paths[:T]
                cam2_paths = cam2_paths[:T]

                cam1_size = get_frame_size(cam1_paths[0])
                cam2_size = get_frame_size(cam2_paths[0])

                for m in models:
                    n_kp = 17 if m == 'yolo' else 33

                    # Detect
                    if m == 'yolo':
                        det1 = extract_yolo_detections(cam1_paths, loaded_models['yolo'], conf=0.05, rot_tta=True, batch_size=8)
                        det2 = extract_yolo_detections(cam2_paths, loaded_models['yolo'], conf=0.05, rot_tta=True, batch_size=8)
                    else:
                        det1 = extract_mediapipe_detections(cam1_paths, loaded_models['mediapipe'], conf=0.15, rot_tta=True)
                        det2 = extract_mediapipe_detections(cam2_paths, loaded_models['mediapipe'], conf=0.15, rot_tta=False)

                    # Track & Check Valid/Invalid
                    _, _, v1_raw, v1_interp = track_and_label_sequence(
                        det1, n_kp=n_kp, model_type=m, frame_size=cam1_size, interpolate=True
                    )
                    _, _, v2_raw, v2_interp = track_and_label_sequence(
                        det2, n_kp=n_kp, model_type=m, frame_size=cam2_size, interpolate=True
                    )

                    # Cả 2 cam cùng valid (cho Early Fusion)
                    both_raw = v1_raw & v2_raw
                    both_interp = v1_interp & v2_interp

                    records.append({
                        'subject': s,
                        'activity': act_id,
                        'activity_name': ACTIVITY_MAP[act_id],
                        'trial': trial_id,
                        'model': m,
                        'total_frames': T,
                        # Cam1
                        'c1_valid_raw': int(v1_raw.sum()),
                        'c1_invalid_raw': int((~v1_raw).sum()),
                        'c1_valid_interp': int(v1_interp.sum()),
                        'c1_invalid_interp': int((~v1_interp).sum()),
                        # Cam2
                        'c2_valid_raw': int(v2_raw.sum()),
                        'c2_invalid_raw': int((~v2_raw).sum()),
                        'c2_valid_interp': int(v2_interp.sum()),
                        'c2_invalid_interp': int((~v2_interp).sum()),
                        # Fused (Cả 2 cam đều có valid pose)
                        'fused_valid': int(both_interp.sum()),
                        'fused_invalid': int((~both_interp).sum()),
                        'fused_valid_pct': round(float(both_interp.mean() * 100), 2),
                    })

                print(f"[PROCESSED] Subject {s} | Activity {act_id} | Trial {trial_id}")

    if 'mediapipe' in loaded_models:
        loaded_models['mediapipe'].close()

    df = pd.DataFrame(records)
    if df.empty:
        print("[WARN] Không có dữ liệu để thống kê.")
        return df

    # In bảng tổng hợp theo Model & Activity
    print("\n" + "="*80)
    print("BÁO CÁO TỔNG HỢP: TỈ LỆ VALID / INVALID THEO ACTIVITY (SAU KHI NỘI SUY)")
    print("="*80)

    summary = df.groupby(['model', 'activity', 'activity_name']).agg({
        'total_frames': 'sum',
        'c1_valid_interp': 'sum',
        'c2_valid_interp': 'sum',
        'fused_valid': 'sum',
    }).reset_index()

    summary['c1_valid_pct'] = (summary['c1_valid_interp'] / summary['total_frames'] * 100).round(1)
    summary['c2_valid_pct'] = (summary['c2_valid_interp'] / summary['total_frames'] * 100).round(1)
    summary['fused_valid_pct'] = (summary['fused_valid'] / summary['total_frames'] * 100).round(1)

    print(summary[['model', 'activity', 'activity_name', 'total_frames', 'c1_valid_pct', 'c2_valid_pct', 'fused_valid_pct']].to_string(index=False))

    # Tổng kết theo Model
    print("\n" + "-"*80)
    print("TỔNG KẾT TOÀN DIỆN THEO MODEL:")
    print("-"*80)
    model_sum = df.groupby('model').agg({
        'total_frames': 'sum',
        'c1_valid_interp': 'sum',
        'c2_valid_interp': 'sum',
        'fused_valid': 'sum',
    }).reset_index()
    model_sum['c1_valid_pct'] = (model_sum['c1_valid_interp'] / model_sum['total_frames'] * 100).round(2)
    model_sum['c2_valid_pct'] = (model_sum['c2_valid_interp'] / model_sum['total_frames'] * 100).round(2)
    model_sum['fused_valid_pct'] = (model_sum['fused_valid'] / model_sum['total_frames'] * 100).round(2)
    print(model_sum[['model', 'total_frames', 'c1_valid_pct', 'c2_valid_pct', 'fused_valid_pct']].to_string(index=False))

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "keypoint_quality_summary.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n[SAVED] Đã lưu chi tiết từng trial vào: {csv_path}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Thống kê chất lượng Keypoint (Valid / Invalid)")
    parser.add_argument('--subjects', type=int, nargs='+', default=[1, 2], help="Danh sách subjects (mặc định: 1 2)")
    parser.add_argument('--models', type=str, nargs='+', default=['yolo', 'mediapipe'], choices=['yolo', 'mediapipe'])
    parser.add_argument('--output_dir', type=str, default="notebook/experiment_quality")
    args = parser.parse_args()

    dataset_path = REPO_ROOT / "UP_fall_dataset"
    out_path = REPO_ROOT / args.output_dir

    evaluate_trials(
        dataset_dir=dataset_path,
        subjects=args.subjects,
        models=args.models,
        output_dir=out_path,
    )

