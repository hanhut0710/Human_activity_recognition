"""
visualize_trial_on_img.py

Visualize keypoints lên ẢNH GỐC (không cần file .npy).
Extract on-the-fly bằng YOLO hoặc MediaPipe.

Usage:
    # Từ trial folder
    python preprocessing/visualize_trial_on_img.py --trial UP_fall_dataset/Subject1/Activity1/Trial1
    
    # Từ 1 ảnh đơn lẻ
    python preprocessing/visualize_trial_on_img.py --image path/to/img.jpg
    
    # Tùy chỉnh
    python preprocessing/visualize_trial_on_img.py --trial <path> --cols 4 --max_frames 16
"""

import argparse
import math
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from preprocessing.extract_keypoint import sequence_from_detections, get_frame_size
from preprocessing.pose_sequence import fix_outliers
from preprocessing.mediapipe_pose import extract_mediapipe_detections
from preprocessing.yolo_pose import extract_yolo_detections


# ============== SKELETON EDGES (giống file trước) ==============

YOLO_KP_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

YOLO_EDGES = [
    (0, 1, (255, 0, 255), 'left_eye'),
    (0, 2, (170, 0, 255), 'right_eye'),
    (1, 3, (255, 0, 85), 'left_ear'),
    (2, 4, (255, 0, 170), 'right_ear'),
    (5, 6, (255, 85, 0), 'shoulders'),
    (5, 7, (255, 170, 0), 'left_upper_arm'),
    (6, 8, (255, 255, 0), 'right_upper_arm'),
    (7, 9, (170, 255, 0), 'left_forearm'),
    (8, 10, (85, 255, 0), 'right_forearm'),
    (5, 11, (255, 0, 0), 'left_torso'),
    (6, 12, (255, 0, 85), 'right_torso'),
    (11, 12, (255, 0, 170), 'hips'),
    (11, 13, (255, 0, 255), 'left_thigh'),
    (12, 14, (170, 0, 255), 'right_thigh'),
    (13, 15, (255, 0, 85), 'left_shin'),
    (14, 16, (255, 0, 170), 'right_shin'),
]

MP_KP_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

MP_EDGES = [
    (0, 1, (200, 200, 200), 'face_l1'),
    (1, 2, (200, 200, 200), 'face_l2'),
    (2, 3, (200, 200, 200), 'face_l3'),
    (3, 7, (200, 200, 200), 'face_l4'),
    (0, 4, (150, 150, 150), 'face_r1'),
    (4, 5, (150, 150, 150), 'face_r2'),
    (5, 6, (150, 150, 150), 'face_r3'),
    (6, 8, (150, 150, 150), 'face_r4'),
    (9, 10, (200, 200, 200), 'mouth'),
    (11, 12, (255, 85, 0), 'shoulders'),
    (11, 13, (255, 170, 0), 'left_upper_arm'),
    (13, 15, (255, 255, 0), 'left_forearm'),
    (12, 14, (170, 255, 0), 'right_upper_arm'),
    (14, 16, (85, 255, 0), 'right_forearm'),
    (11, 23, (255, 0, 0), 'left_torso'),
    (12, 24, (255, 0, 85), 'right_torso'),
    (23, 24, (255, 0, 170), 'hips'),
    (23, 25, (255, 0, 255), 'left_thigh'),
    (25, 27, (255, 0, 85), 'left_shin'),
    (27, 29, (170, 0, 255), 'left_foot'),
    (27, 31, (170, 0, 255), 'left_foot_idx'),
    (24, 26, (255, 0, 170), 'right_thigh'),
    (26, 28, (255, 0, 170), 'right_shin'),
    (28, 30, (170, 0, 170), 'right_foot'),
    (28, 32, (170, 0, 170), 'right_foot_idx'),
    (15, 17, (200, 200, 0), 'l_pinky'),
    (15, 19, (200, 200, 0), 'l_index'),
    (15, 21, (200, 200, 0), 'l_thumb'),
    (16, 18, (100, 200, 0), 'r_pinky'),
    (16, 20, (100, 200, 0), 'r_index'),
    (16, 22, (100, 200, 0), 'r_thumb'),
]


# ============== KEYPOINT EXTRACTION ==============

def extract_yolo_one_image(img_bgr, model, conf_thresh=0.25):
    """
    Detect keypoint trên 1 ảnh bằng YOLO.
    Returns: (n_kp, 3) array với [x_pixel, y_pixel, conf]
             Nếu không detect → zeros(17, 3)
    """
    results = model(img_bgr, verbose=False, conf=conf_thresh)
    if not results or results[0].keypoints is None or len(results[0].keypoints) == 0:
        return np.zeros((17, 3), dtype=np.float32)
    
    r = results[0]
    if len(r.keypoints) > 1:
        # Chọn bbox lớn nhất
        boxes = r.boxes.xywh.cpu().numpy()
        areas = boxes[:, 2] * boxes[:, 3]
        best_idx = int(areas.argmax())
    else:
        best_idx = 0
    
    return r.keypoints[best_idx].data[0].cpu().numpy()


def extract_mp_one_image(img_bgr, pose, conf_thresh=0.5):
    """
    Detect keypoint trên 1 ảnh bằng MediaPipe.
    Returns: (33, 3) array với [x_norm, y_norm, visibility]
    """
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = pose.detect(mp_img)
    
    kps = np.zeros((33, 3), dtype=np.float32)
    if result.pose_landmarks:
        for i, lm in enumerate(result.pose_landmarks[0]):
            kps[i, 0] = lm.x * w       # convert về pixel
            kps[i, 1] = lm.y * h
            kps[i, 2] = lm.visibility
    
    return kps


# ============== DRAW SKELETON ON IMAGE ==============

def draw_skeleton_on_ax(ax, img_bgr, kp, edges, conf_thresh=0.3, title=None):
    """
    Vẽ ảnh gốc + skeleton lên axes.
    img_bgr: (H, W, 3) ảnh BGR
    kp: (n_kp, 3) - nếu YOLO: [x_pixel, y_pixel, conf]
                - nếu MediaPipe: [x_pixel, y_pixel, visibility]
    """
    # Convert BGR → RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    ax.imshow(img_rgb)
    h, w = img_bgr.shape[:2]
    
    n_valid = int((kp[:, 2] > conf_thresh).sum())
    n_total = kp.shape[0]
    
    # Vẽ edges
    for a, b, color, _ in edges:
        if kp[a, 2] > conf_thresh and kp[b, 2] > conf_thresh:
            ax.plot(
                [kp[a, 0], kp[b, 0]],
                [kp[a, 1], kp[b, 1]],
                color=[c/255 for c in color],
                linewidth=2.5,
                solid_capstyle='round',
            )
    
    # Vẽ keypoints
    for i in range(kp.shape[0]):
        if kp[i, 2] > conf_thresh:
            color = 'lime' if kp[i, 2] > 0.7 else 'yellow'
            ax.scatter(
                kp[i, 0], kp[i, 1],
                s=50, c=color, edgecolors='black', linewidths=1.2,
                zorder=3,
            )
    
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)  # invert Y (image coords)
    ax.axis('off')
    
    if title:
        ax.set_title(title, fontsize=10, color='black')
    
    # Stats overlay
    ax.text(
        0.02, 0.98, f"kpts: {n_valid}/{n_total}",
        transform=ax.transAxes, fontsize=8, color='white',
        verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.6)
    )


# ============== MAIN ==============

def visualize_image(img_path: Path, model_type='yolo', conf_thresh=0.25, output=None):
    """Visualize 1 ảnh đơn lẻ"""
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[ERROR] Cannot read {img_path}")
        return
    
    if model_type == 'yolo':
        from preprocessing.yolo_pose import get_model
        model = get_model()
        kp = extract_yolo_one_image(img, model, conf_thresh=conf_thresh)
        edges = YOLO_EDGES
    else:
        from preprocessing.mediapipe_pose import get_model
        pose = get_model()
        kp = extract_mp_one_image(img, pose, conf_thresh=conf_thresh)
        edges = MP_EDGES
        pose.close()
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    draw_skeleton_on_ax(
        ax, img, kp, edges, conf_thresh=conf_thresh,
        title=f"{img_path.name} ({model_type})"
    )
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=100, bbox_inches='tight')
        print(f"[SAVED] {output}")
    else:
        plt.show()
    plt.close(fig)


def visualize_raw_trial(trial_path, cols=4, max_frames=None, output=None, show=True):
    """
    Visualize các ảnh gốc của trial từ 2 camera (chưa dùng model trích xuất keypoints).

    Args:
        trial_path: Đường dẫn tới thư mục trial (chứa Camera1/ và Camera2/).
        cols: Số cột hiển thị (mỗi frame gồm 2 hàng: Cam1 trên, Cam2 dưới).
        max_frames: Số frame tối đa hiển thị (None = tất cả).
        output: Đường dẫn lưu ảnh PNG (None = hiển thị hoặc trả về figure).
        show: Nếu True và output=None thì gọi plt.show(); nếu False thì trả về matplotlib Figure.
    """
    trial_dir = Path(trial_path)
    IMG_EXTS = {'.jpg', '.jpeg', '.png'}
    cam1_dir = trial_dir / 'Camera1'
    cam2_dir = trial_dir / 'Camera2'

    cam1_frames = sorted([p for p in cam1_dir.iterdir() if p.suffix.lower() in IMG_EXTS]) \
                  if cam1_dir.is_dir() else []
    cam2_frames = sorted([p for p in cam2_dir.iterdir() if p.suffix.lower() in IMG_EXTS]) \
                  if cam2_dir.is_dir() else []

    if not cam1_frames or not cam2_frames:
        print(f"[ERROR] Missing camera. Cam1: {len(cam1_frames)}, Cam2: {len(cam2_frames)}")
        return None

    T_total = min(len(cam1_frames), len(cam2_frames))
    if max_frames is not None and T_total > max_frames:
        indices = np.linspace(0, T_total - 1, max_frames, dtype=int)
    else:
        indices = np.arange(T_total)

    n_show = len(indices)
    n_rows = math.ceil(n_show / cols)

    if n_show > 30:
        import sys
        est_h = n_rows * 2 * 3
        print(f"[WARNING] Visualizing {n_show} frames → figure ~{est_h:.0f} inches tall. "
              f"Consider max_frames=12 (or fewer).", file=sys.stderr)

    sample_img = cv2.imread(str(cam1_frames[0]))
    if sample_img is None:
        print(f"[ERROR] Cannot read {cam1_frames[0]}")
        return None

    img_h, img_w = sample_img.shape[:2]
    img_aspect = img_h / img_w

    subplot_w = 3.0
    subplot_h = subplot_w * img_aspect
    fig_w = cols * subplot_w
    fig_h = n_rows * 2 * subplot_h

    target_w = int(subplot_w * 100)
    target_h = int(target_w * img_aspect)

    fig, axes = plt.subplots(
        n_rows * 2, cols,
        figsize=(fig_w, fig_h),
        constrained_layout=False,
    )

    if n_rows * 2 == 1:
        axes = np.array([[axes]])
    elif cols == 1:
        axes = axes.reshape(-1, 1)

    for plot_idx in range(n_show, n_rows * cols):
        row_block = plot_idx // cols
        col = plot_idx % cols
        axes[row_block * 2, col].axis('off')
        axes[row_block * 2, col].set_visible(False)
        axes[row_block * 2 + 1, col].axis('off')
        axes[row_block * 2 + 1, col].set_visible(False)

    for plot_idx, frame_idx in enumerate(indices):
        row_block = plot_idx // cols
        col = plot_idx % cols

        ax1 = axes[row_block * 2, col]
        ax2 = axes[row_block * 2 + 1, col]

        for ax, frame_path, cam_label in (
            (ax1, cam1_frames[frame_idx], "Cam1"),
            (ax2, cam2_frames[frame_idx], "Cam2"),
        ):
            img_bgr = cv2.imread(str(frame_path))
            if img_bgr is not None:
                img_resized = cv2.resize(img_bgr, (target_w, target_h))
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                ax.imshow(img_rgb)
            ax.axis('off')
            ax.set_title(f"{cam_label}: {frame_path.name}", fontsize=10, color='black')

    title_str = (
        f"{trial_dir.parent.parent.name}/{trial_dir.parent.name}/{trial_dir.name}"
        f"  |  raw  |  {n_show}/{T_total} frames"
    )
    fig.text(0.5, 0.985, title_str,
             ha='center', va='top', fontsize=9, fontweight='bold')

    fig.subplots_adjust(
        left=0.01, right=0.99,
        top=0.96,
        bottom=0.02,
        hspace=0.08,
        wspace=0.04,
    )

    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(
            output_path, dpi=120,
            bbox_inches=None,
            pad_inches=0.0,
        )
        print(f"[SAVED] {output_path}")
        plt.close(fig)
        return None

    if show:
        plt.show()
        plt.close(fig)
        return None

    return fig


def visualize_trial(trial_dir: Path, model_type='yolo', cols=4, max_frames=None,
                    conf_thresh=0.25, output=None, interpolate=None,
                    exclusion_zones=None, relink_max_dist_ratio=0.25,
                    rot_tta=True):
    """
    Visualize tất cả frame của trial (2 camera), ghép thành 1 figure lớn.
    """
    # Cảnh báo nếu visualize quá nhiều frame → figure siêu cao
    IMG_EXTS = {'.jpg', '.jpeg', '.png'}
    cam1_dir = trial_dir / 'Camera1'
    cam2_dir = trial_dir / 'Camera2'
    
    cam1_frames = sorted([p for p in cam1_dir.iterdir() if p.suffix.lower() in IMG_EXTS]) \
                  if cam1_dir.is_dir() else []
    cam2_frames = sorted([p for p in cam2_dir.iterdir() if p.suffix.lower() in IMG_EXTS]) \
                  if cam2_dir.is_dir() else []

    cam1_size = get_frame_size(cam1_frames[0]) if cam1_frames else None
    cam2_size = get_frame_size(cam2_frames[0]) if cam2_frames else None
    
    if not cam1_frames or not cam2_frames:
        print(f"[ERROR] Missing camera. Cam1: {len(cam1_frames)}, Cam2: {len(cam2_frames)}")
        return
    
    T_total = min(len(cam1_frames), len(cam2_frames))
    
    if max_frames is not None and T_total > max_frames:
        indices = np.linspace(0, T_total - 1, max_frames, dtype=int)
    else:
        indices = np.arange(T_total)
    
    n_show = len(indices)
    n_rows = math.ceil(n_show / cols)

    # Cảnh báo nếu figure quá cao (viewer sẽ phải scroll rất nhiều)
    if n_show > 30:
        import sys
        est_h = n_rows * 2 * 3
        print(f"[WARNING] Visualizing {n_show} frames → figure ~{est_h:.0f} inches tall. "
              f"Consider --max_frames 12 (or fewer).", file=sys.stderr)

    # Load model
    if model_type == 'yolo':
        from preprocessing.yolo_pose import get_model
        model = get_model()
        edges = YOLO_EDGES
    else:
        from preprocessing.mediapipe_pose import get_model
        pose = get_model()
        edges = MP_EDGES
    
    # ===== KEY FIX: tính figsize dựa trên ảnh THỰC TẾ =====
    # Đọc 1 ảnh để biết aspect ratio
    sample_img = cv2.imread(str(cam1_frames[0]))
    img_h, img_w = sample_img.shape[:2]
    img_aspect = img_h / img_w
    
    # Mỗi subplot có width = 1 unit, height = img_aspect units
    # Figure width = cols * 3 inches, mỗi subplot width = 3 inches
    # Figure height = n_rows * 2 (cam1+cam2) * (3 * img_aspect) inches
    subplot_w = 3.0
    subplot_h = subplot_w * img_aspect
    
    fig_w = cols * subplot_w
    fig_h = n_rows * 2 * subplot_h  # *2 vì cam1+cam2
    
    # Resize ảnh cho nhanh
    target_w = int(subplot_w * 100)  # ~300px
    target_h = int(target_w * img_aspect)

    # === Tạo figure ===
    # FIX B: constrained_layout=False để kiểm soát spacing thủ công
    fig, axes = plt.subplots(
        n_rows * 2, cols,
        figsize=(fig_w, fig_h),
        constrained_layout=False,
    )

    # Đảm bảo axes là 2D array
    if n_rows * 2 == 1:
        axes = np.array([[axes]])
    elif cols == 1:
        axes = axes.reshape(-1, 1)

    # Ẩn các axes trống khi n_show < n_rows * cols
    for plot_idx in range(n_show, n_rows * cols):
        row_block = plot_idx // cols
        col = plot_idx % cols
        axes[row_block * 2, col].axis('off')
        axes[row_block * 2, col].set_visible(False)
        axes[row_block * 2 + 1, col].axis('off')
        axes[row_block * 2 + 1, col].set_visible(False)

    try:
        # - YOLO: bật fallback rot_tta cho cả Cam1 và Cam2 (đã bỏ qua người quan sát nền), dùng conf=0.05 khi detect
        # - MediaPipe: chỉ áp dụng fallback rot_tta cho Cam1; Cam2 luôn tắt rot_tta (False)
        if model_type == 'yolo':
            det_conf = min(float(conf_thresh), 0.05)
            kp1_list = extract_yolo_detections(
                cam1_frames[:T_total], model, conf=det_conf, rot_tta=rot_tta,
                exclusion_zones=exclusion_zones,
            )
            kp2_list = extract_yolo_detections(
                cam2_frames[:T_total], model, conf=det_conf, rot_tta=rot_tta,
                exclusion_zones=exclusion_zones,
            )
        else:
            det_conf = min(float(conf_thresh), 0.15)
            kp1_list = extract_mediapipe_detections(
                cam1_frames[:T_total], pose, conf=det_conf, rot_tta=rot_tta,
                exclusion_zones=exclusion_zones,
            )
            kp2_list = extract_mediapipe_detections(
                cam2_frames[:T_total], pose, conf=det_conf, rot_tta=False,
                exclusion_zones=exclusion_zones,
            )
    finally:
        if model_type != 'yolo':
            pose.close()

    do_interpolate = interpolate if interpolate is not None else (
        output is not None and "with_interpolation" in str(output)
    )
    
    n_kp = 17 if model_type == 'yolo' else 33
    detections_cam1_all = sequence_from_detections(
        kp1_list, n_kp=n_kp, frame_size=cam1_size, interpolate=do_interpolate,
        exclusion_zones=exclusion_zones, relink_max_dist_ratio=relink_max_dist_ratio,
    )
    detections_cam2_all = sequence_from_detections(
        kp2_list, n_kp=n_kp, frame_size=cam2_size, interpolate=do_interpolate,
        exclusion_zones=exclusion_zones, relink_max_dist_ratio=relink_max_dist_ratio,
    )

    detections_cam1 = detections_cam1_all[indices]
    detections_cam2 = detections_cam2_all[indices]

    kp1_scale = np.array([
        target_w / img_w,
        target_h / img_h,
        1.0
    ], dtype=np.float32)

    kp2_scale = kp1_scale.copy()

    for i in range(len(detections_cam1)):
        detections_cam1[i] = detections_cam1[i] * kp1_scale

    for i in range(len(detections_cam2)):
        detections_cam2[i] = detections_cam2[i] * kp2_scale

    for plot_idx, frame_idx in enumerate(indices):
        row_block = plot_idx // cols
        col = plot_idx % cols
        
        ax1 = axes[row_block * 2, col]
        ax2 = axes[row_block * 2 + 1, col]

        draw_skeleton_on_ax(
            ax1, cv2.resize(cv2.imread(str(cam1_frames[frame_idx])), (target_w, target_h)),
            detections_cam1[plot_idx], edges, conf_thresh=conf_thresh,
            title=f"Cam1: {cam1_frames[frame_idx].name}"
        )
        draw_skeleton_on_ax(
            ax2, cv2.resize(cv2.imread(str(cam2_frames[frame_idx])), (target_w, target_h)),
            detections_cam2[plot_idx], edges, conf_thresh=conf_thresh,
            title=f"Cam2: {cam2_frames[frame_idx].name}"
        )

    # === Title sát mép trên, không chiếm axes ===
    title_str = (
        f"{trial_dir.parent.parent.name}/{trial_dir.parent.name}/{trial_dir.name}"
        f"  |  {model_type}"
        + (" (interpolated)" if do_interpolate else "")
        + f"  |  {n_show}/{T_total} frames"
    )
    # FIX A: dùng fig.text thay vì suptitle để tránh bbox_inches='tight' tạo margin top
    fig.text(0.5, 0.985, title_str,
             ha='center', va='top', fontsize=9, fontweight='bold')

    # FIX: subplots_adjust kiểm soát spacing thủ công
    fig.subplots_adjust(
        left=0.01, right=0.99,
        top=0.96,      # chừa 4% trên cho title
        bottom=0.02,
        hspace=0.08,
        wspace=0.04,
    )

    # === Lưu ===
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        # FIX D: bỏ bbox_inches='tight' để figure đúng kích thước đã tính
        plt.savefig(
            output, dpi=120,
            bbox_inches=None,
            pad_inches=0.0,
        )
        print(f"[SAVED] {output}")
    else:
        plt.show()
    plt.close(fig)

# ============== CLI ==============

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize skeleton lên ảnh gốc (không cần .npy)"
    )
    parser.add_argument('--trial', type=str, default=None,
                        help="Path tới trial: UP_fall_dataset/Subject1/Activity1/Trial1")
    parser.add_argument('--image', type=str, default=None,
                        help="Path tới 1 ảnh đơn lẻ")
    parser.add_argument('--model', type=str, default='yolo',
                        choices=['yolo', 'mediapipe'],
                        help="Pose model")
    parser.add_argument('--cols', type=int, default=4,
                        help="Số cột (mỗi frame chiếm 1 cột)")
    parser.add_argument('--max_frames', type=int, default=None,
                        help="Số frame tối đa hiển thị (None = tất cả)")
    parser.add_argument('--conf', type=float, default=0.25,
                        help="Confidence threshold")
    parser.add_argument('--output', type=str, default=None,
                        help="Path lưu PNG (None = hiển thị)")
    
    args = parser.parse_args()
    
    if args.image:
        visualize_image(
            Path(args.image), model_type=args.model,
            conf_thresh=args.conf, output=Path(args.output) if args.output else None
        )
    elif args.trial:
        visualize_trial(
            Path(args.trial), model_type=args.model,
            cols=args.cols, max_frames=args.max_frames,
            conf_thresh=args.conf, output=Path(args.output) if args.output else None
        )
    else:
        # Default: thử trial đầu tiên
        default = Path("UP_fall_dataset/Subject1/Activity1/Trial1")
        if default.exists():
            print(f"[INFO] Using default trial: {default}")
            visualize_trial(
                default, model_type=args.model,
                cols=args.cols, max_frames=args.max_frames,
                conf_thresh=args.conf, output=Path(args.output) if args.output else None
            )
        else:
            parser.error("Phải truyền --trial hoặc --image")