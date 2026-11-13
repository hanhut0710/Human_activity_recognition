import torch
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

try:
    from .normalize_skeleton import normalize_skeleton
    from .pose_sequence import nms_detections
except (ImportError, ValueError):
    from normalize_skeleton import normalize_skeleton
    from pose_sequence import nms_detections


MODEL_PATH = Path(__file__).resolve().parent.parent / "models"

MODEL_NAME = MODEL_PATH / "yolo11m-pose.pt"

DEVICE = "0"
IMAGE_SIZE = 640

def get_model(model_name=MODEL_NAME, device=None) -> YOLO:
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

    # Góc trên bên phải của Cam2 nơi người quan sát mặc áo đỏ đứng cố định
    if W > 0 and H > 0:
        if (cx / W) > 0.64 and (cy / H) < 0.52 and (bh / H) < 0.36:
            return True

    return False


def extract_yolo_detections(
    image_paths,
    yolo_model,
    conf=0.05,
    rot_tta=True,
    batch_size=8,
    exclusion_zones=None,
    device=None,
):
    """
    Extract every person detected in each image using YOLO-pose.

    Hỗ trợ Fallback Rotation Test-Time Augmentation (rot_tta=True):
    - Chạy góc 0° chuẩn trước và lọc NMS đa tiêu chí trên mọi frame.
    - Nếu góc 0° không tìm thấy người mục tiêu (ngoài vùng exclusion/observer),
      tự động xoay ảnh (90° CW, 90° CCW, 180°) để cứu các frame ngã/chúc đầu.
    - Ánh xạ ngược toạ độ keypoints và bbox về không gian gốc.

    Args:
        image_paths: list[Path] of image files
        yolo_model: loaded YOLO pose model
        conf: minimum detection confidence (default 0.05)
        rot_tta: boolean, bật xoay ảnh TTA để cứu các frame ngã
        batch_size: số lượng ảnh xử lý cùng lúc (default 8)
        exclusion_zones: optional list of (x1, y1, x2, y2) vùng loại trừ
        device: '0' (GPU) hoặc 'cpu' (mặc định lấy theo DEVICE='0')
    Returns:
        list[list[dict]] with one list per frame. Each detection contains:
        {"bbox": (x1, y1, x2, y2), "keypoints": (17, 3), "score": float}
    """
    dev = device if device is not None else DEVICE
    T = len(image_paths)
    detections_by_frame = [[] for _ in range(T)]

    if T == 0:
        return detections_by_frame

    def _parse_yolo_results(results, orig_shapes, rot_mode=0):
        """Helper tách detections từ YOLO results và chuyển đổi toạ độ nếu có xoay ảnh.
        rot_mode: 0 = gốc, 1 = CW 90, 2 = CCW 90, 3 = 180
        """
        batch_dets = []
        for idx, r in enumerate(results):
            H, W = orig_shapes[idx]
            frame_dets = []
            if r.keypoints is None or len(r.keypoints) == 0:
                batch_dets.append(frame_dets)
                continue
            if r.boxes is None or r.boxes.xyxy is None or r.boxes.conf is None:
                batch_dets.append(frame_dets)
                continue

            boxes = r.boxes.xyxy
            confidences = r.boxes.conf
            if hasattr(boxes, "cpu"):
                boxes = boxes.cpu().numpy()
            else:
                boxes = np.asarray(boxes)
            if hasattr(confidences, "cpu"):
                confidences = confidences.cpu().numpy()
            else:
                confidences = np.asarray(confidences)

            num_detections = min(len(boxes), len(r.keypoints), len(confidences))
            for i in range(num_detections):
                kp_data = r.keypoints[i].data
                if hasattr(kp_data, "cpu"):
                    kp_data = kp_data.cpu().numpy()
                else:
                    kp_data = np.asarray(kp_data)

                if kp_data.ndim == 3:
                    kp_data = kp_data[0]
                if kp_data.shape != (17, 3):
                    continue

                kp_orig = kp_data.copy()
                if rot_mode == 1:  # CW 90: x = rot_y, y = H - 1 - rot_x
                    kp_orig[:, 0] = kp_data[:, 1]
                    kp_orig[:, 1] = float(H - 1) - kp_data[:, 0]
                elif rot_mode == 2:  # CCW 90: x = W - 1 - rot_y, y = rot_x
                    kp_orig[:, 0] = float(W - 1) - kp_data[:, 1]
                    kp_orig[:, 1] = kp_data[:, 0]
                elif rot_mode == 3:  # 180: x = W - 1 - rot_x, y = H - 1 - rot_y
                    kp_orig[:, 0] = float(W - 1) - kp_data[:, 0]
                    kp_orig[:, 1] = float(H - 1) - kp_data[:, 1]

                if rot_mode == 0:
                    # Ở góc 0°, chỉ giữ các detection có độ tự tin chuẩn (>= 0.22) để:
                    # 1) Tránh bắt nhầm bóng người/nhiễu nền có score thấp (0.05-0.15)
                    # 2) Khi người ngã làm score góc 0° tụt xuống thấp, hệ thống biết để kích hoạt Fallback rot_tta
                    if float(confidences[i]) < max(conf, 0.22):
                        continue
                    valid = kp_orig[:, 2] >= 0.10
                    if int(np.sum(valid)) < 3:
                        continue
                    x1 = float(np.clip(np.min(kp_orig[valid, 0]), 0.0, W))
                    y1 = float(np.clip(np.min(kp_orig[valid, 1]), 0.0, H))
                    x2 = float(np.clip(np.max(kp_orig[valid, 0]), 0.0, W))
                    y2 = float(np.clip(np.max(kp_orig[valid, 1]), 0.0, H))
                    if max(x2 - x1, y2 - y1) < float(min(H, W)) * 0.05:
                        continue
                else:
                    # Ở góc xoay != 0°, tái tạo bbox từ các keypoints hợp lệ và lọc bỏ nhiễu nền/tường/cửa sổ
                    if float(confidences[i]) < conf:
                        continue
                    valid = kp_orig[:, 2] >= 0.10
                    if int(np.sum(valid)) < 4:
                        continue
                    x1 = float(np.clip(np.min(kp_orig[valid, 0]), 0.0, W))
                    y1 = float(np.clip(np.min(kp_orig[valid, 1]), 0.0, H))
                    x2 = float(np.clip(np.max(kp_orig[valid, 0]), 0.0, W))
                    y2 = float(np.clip(np.max(kp_orig[valid, 1]), 0.0, H))
                    if max(x2 - x1, y2 - y1) < float(min(H, W)) * 0.12:
                        continue
                    # Người ngã luôn nằm ở nửa dưới khung hình (trên đệm/sàn), không thể lơ lửng ở nửa trên (cửa sổ/tường)
                    cy_rot = 0.5 * (y1 + y2)
                    if H > 0 and (cy_rot / float(H)) < 0.52:
                        continue

                rot_weight = 1.0 if rot_mode == 0 else 0.85
                frame_dets.append(
                    {
                        "bbox": (x1, y1, x2, y2),
                        "centroid": np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32),
                        "keypoints": kp_orig,
                        "score": float(confidences[i]) * rot_weight,
                    }
                )
            # Luôn chạy NMS đa tiêu chí để loại bỏ 2 box trùng nhau trên cùng 1 người
            if len(frame_dets) > 1:
                frame_dets = nms_detections(frame_dets, iou_thresh=0.30, ios_thresh=0.65, dist_thresh=25.0)
            batch_dets.append(frame_dets)
        return batch_dets

    for batch_start in range(0, T, batch_size):
        batch_paths = image_paths[batch_start : batch_start + batch_size]
        batch_imgs = [cv2.imread(str(p)) for p in batch_paths]
        orig_shapes = [(im.shape[0], im.shape[1]) if im is not None else (224, 224) for im in batch_imgs]

        # 1. Inference góc 0 độ chuẩn với torch.no_grad() để giải phóng VRAM ngay lập tức
        with torch.no_grad():
            res_norm = yolo_model(
                batch_paths,
                verbose=False,
                batch=batch_size,
                device=dev,
                conf=conf,
                imgsz=IMAGE_SIZE,
            )
            norm_dets = _parse_yolo_results(res_norm, orig_shapes, rot_mode=0)
            del res_norm

        # 2 & 3. Fallback Rotation TTA: kích hoạt khi góc 0° không bắt được người mục tiêu
        #        (bỏ qua người quan sát đứng cố định ở góc nền / exclusion_zones)
        if rot_tta:
            missed_indices = []
            for idx, d in enumerate(norm_dets):
                if batch_imgs[idx] is None:
                    continue
                H, W = orig_shapes[idx]
                fg_dets = [
                    det for det in d
                    if not _is_in_exclusion_or_observer_zone(det, W, H, exclusion_zones)
                ]
                if len(fg_dets) == 0:
                    missed_indices.append(idx)

            if missed_indices:
                missed_shapes = [orig_shapes[idx] for idx in missed_indices]
                rot_conf = conf

                imgs_cw = [cv2.rotate(batch_imgs[idx], cv2.ROTATE_90_CLOCKWISE) for idx in missed_indices]
                with torch.no_grad():
                    res_cw = yolo_model(
                        imgs_cw,
                        verbose=False,
                        batch=len(imgs_cw),
                        device=dev,
                        conf=rot_conf,
                        imgsz=IMAGE_SIZE,
                    )
                    cw_dets = _parse_yolo_results(res_cw, missed_shapes, rot_mode=1)
                    del res_cw

                imgs_ccw = [cv2.rotate(batch_imgs[idx], cv2.ROTATE_90_COUNTERCLOCKWISE) for idx in missed_indices]
                with torch.no_grad():
                    res_ccw = yolo_model(
                        imgs_ccw,
                        verbose=False,
                        batch=len(imgs_ccw),
                        device=dev,
                        conf=rot_conf,
                        imgsz=IMAGE_SIZE,
                    )
                    ccw_dets = _parse_yolo_results(res_ccw, missed_shapes, rot_mode=2)
                    del res_ccw

                for m_pos, idx in enumerate(missed_indices):
                    H, W = orig_shapes[idx]
                    rot_candidates = [
                        det for det in (cw_dets[m_pos] + ccw_dets[m_pos])
                        if not _is_in_exclusion_or_observer_zone(det, W, H, exclusion_zones)
                    ]
                    if len(rot_candidates) == 0:
                        img_180 = cv2.rotate(batch_imgs[idx], cv2.ROTATE_180)
                        with torch.no_grad():
                            res_180 = yolo_model(
                                [img_180],
                                verbose=False,
                                batch=1,
                                device=dev,
                                conf=rot_conf,
                                imgsz=IMAGE_SIZE,
                            )
                            dets_180 = _parse_yolo_results(res_180, [(H, W)], rot_mode=3)
                            del res_180
                        rot_candidates = [
                            det for det in dets_180[0]
                            if not _is_in_exclusion_or_observer_zone(det, W, H, exclusion_zones)
                        ]
                    if rot_candidates:
                        # Chỉ chọn duy nhất 1 detection tốt nhất từ góc xoay để không sinh track trùng lặp
                        rot_candidates.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
                        best_rot = rot_candidates[0]
                        norm_dets[idx] = nms_detections(
                            norm_dets[idx] + [best_rot],
                            iou_thresh=0.25,
                            ios_thresh=0.60,
                            dist_thresh=25.0,
                        )

        for idx in range(len(batch_imgs)):
            t = batch_start + idx
            if t >= T:
                break
            detections_by_frame[t] = norm_dets[idx]

        del batch_imgs
        if torch.cuda.is_available() and batch_start % 64 == 0:
            torch.cuda.empty_cache()

    return detections_by_frame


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


