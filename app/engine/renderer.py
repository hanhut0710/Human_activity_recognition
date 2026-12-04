"""
app/engine/renderer.py

OpenCV visualization utilities:
- Skeleton & bounding box overlay on live BGR frames
- 2D normalized skeleton canvas when raw images are absent
- Top HUD status bar & flashing Fall Alert banner
- Standby / Error JPEG placeholders
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config.Config import CLIP_COORD_VAL, MIN_KP_CONF
from preprocessing.feature_engineering import rectify_single_camera

YOLO_SKELETON_EDGES: List[Tuple[int, int, Tuple[int, int, int]]] = [
    (0, 1, (255, 0, 255)),
    (0, 2, (255, 0, 170)),
    (1, 3, (85, 0, 255)),
    (2, 4, (170, 0, 255)),
    (5, 6, (0, 85, 255)),
    (5, 7, (0, 170, 255)),
    (6, 8, (0, 255, 255)),
    (7, 9, (0, 255, 170)),
    (8, 10, (0, 255, 85)),
    (5, 11, (0, 0, 255)),
    (6, 12, (85, 0, 255)),
    (11, 12, (170, 0, 255)),
    (11, 13, (255, 0, 255)),
    (12, 14, (255, 0, 170)),
    (13, 15, (85, 0, 255)),
    (14, 16, (170, 0, 255)),
]

MP_SKELETON_EDGES: List[Tuple[int, int, Tuple[int, int, int]]] = [
    (0, 1, (200, 200, 200)),
    (1, 2, (200, 200, 200)),
    (2, 3, (200, 200, 200)),
    (3, 7, (200, 200, 200)),
    (0, 4, (150, 150, 150)),
    (4, 5, (150, 150, 150)),
    (5, 6, (150, 150, 150)),
    (6, 8, (150, 150, 150)),
    (9, 10, (200, 200, 200)),
    (11, 12, (0, 85, 255)),
    (11, 13, (0, 170, 255)),
    (13, 15, (0, 255, 255)),
    (12, 14, (0, 255, 170)),
    (14, 16, (0, 255, 85)),
    (11, 23, (0, 0, 255)),
    (12, 24, (85, 0, 255)),
    (23, 24, (170, 0, 255)),
    (23, 25, (255, 0, 255)),
    (25, 27, (85, 0, 255)),
    (27, 29, (255, 0, 170)),
    (27, 31, (255, 0, 170)),
    (24, 26, (170, 0, 255)),
    (26, 28, (170, 0, 255)),
    (28, 30, (170, 0, 170)),
    (28, 32, (170, 0, 170)),
    (15, 17, (0, 200, 200)),
    (15, 19, (0, 200, 200)),
    (15, 21, (0, 200, 200)),
    (16, 18, (0, 200, 100)),
    (16, 20, (0, 200, 100)),
    (16, 22, (0, 200, 100)),
]

CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "fall": (48, 48, 255),
    "walking": (255, 180, 60),
    "standing": (90, 210, 90),
    "sitting": (220, 180, 70),
    "picking_up": (0, 190, 255),
    "jumping": (255, 110, 220),
    "lying": (170, 170, 170),
}


def draw_skeleton_on_frame(
    frame_bgr: np.ndarray,
    kp_pixel: Optional[np.ndarray],
    model_type: str = "yolo",
    bbox: Optional[Tuple[float, float, float, float]] = None,
    conf_thresh: float = MIN_KP_CONF,
) -> np.ndarray:
    """Draw skeleton edges, joints, and tracked bounding box directly on a BGR image."""
    if bbox is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (255, 200, 40), 2)

    if kp_pixel is None:
        return frame_bgr

    edges = YOLO_SKELETON_EDGES if model_type == "yolo" else MP_SKELETON_EDGES
    for a, b, color_bgr in edges:
        if a < len(kp_pixel) and b < len(kp_pixel):
            if kp_pixel[a, 2] >= conf_thresh and kp_pixel[b, 2] >= conf_thresh:
                pt1 = (int(round(kp_pixel[a, 0])), int(round(kp_pixel[a, 1])))
                pt2 = (int(round(kp_pixel[b, 0])), int(round(kp_pixel[b, 1])))
                cv2.line(frame_bgr, pt1, pt2, color_bgr, 2, lineType=cv2.LINE_AA)

    for i in range(len(kp_pixel)):
        conf = float(kp_pixel[i, 2])
        if conf >= conf_thresh:
            pt = (int(round(kp_pixel[i, 0])), int(round(kp_pixel[i, 1])))
            joint_color = (60, 240, 60) if conf >= 0.6 else (0, 220, 255)
            cv2.circle(frame_bgr, pt, 4, joint_color, -1, lineType=cv2.LINE_AA)
            cv2.circle(frame_bgr, pt, 4, (20, 20, 20), 1, lineType=cv2.LINE_AA)

    return frame_bgr


def render_normalized_camera_view(
    kp_norm: np.ndarray,
    model_type: str = "yolo",
    cam_label: str = "Camera 1",
    width: int = 480,
    height: int = 360,
) -> np.ndarray:
    """Render a clean 2D viewport for pre-extracted normalized keypoints."""
    canvas = np.full((height, width, 3), (24, 28, 36), dtype=np.uint8)

    for gx in range(0, width, 40):
        cv2.line(canvas, (gx, 0), (gx, height), (36, 41, 52), 1)
    for gy in range(0, height, 40):
        cv2.line(canvas, (0, gy), (width, gy), (36, 41, 52), 1)

    cx, cy = width // 2, int(height * 0.48)
    cv2.line(canvas, (cx, 36), (cx, height - 18), (50, 58, 72), 1)
    cv2.line(canvas, (20, cy), (width - 20, cy), (50, 58, 72), 1)

    cv2.putText(
        canvas,
        cam_label,
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (215, 225, 240),
        2,
        cv2.LINE_AA,
    )

    if float(np.abs(kp_norm[:, :2]).sum()) <= 1e-4:
        cv2.putText(
            canvas,
            "NO POSE / CAMERA DROPPED",
            (width // 2 - 135, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (110, 120, 145),
            2,
            cv2.LINE_AA,
        )
        return canvas

    rect = rectify_single_camera(
        kp_norm[None, :, :],
        model_type=model_type,
        min_conf=MIN_KP_CONF,
        clip_val=CLIP_COORD_VAL,
    )[0]

    scale_px = min(width, height) * 0.19
    kp_px = rect.copy()
    kp_px[:, 0] = cx + rect[:, 0] * scale_px
    kp_px[:, 1] = cy + rect[:, 1] * scale_px

    draw_skeleton_on_frame(canvas, kp_px, model_type=model_type, bbox=None, conf_thresh=MIN_KP_CONF)
    return canvas


def draw_hud_overlay(frame_bgr: np.ndarray, snapshot: Dict[str, Any]) -> np.ndarray:
    """Overlay real-time status bar, predicted action, FPS, and flashing fall banner."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    bar_h = 58
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (16, 20, 28), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

    pred_cls = snapshot["predicted_class"]
    pred_prob = snapshot["predicted_prob"] * 100.0
    fall_prob = snapshot["fall_prob"] * 100.0
    fps = snapshot["fps"]
    buf_sz = snapshot["buffer_size"]
    win_sz = snapshot["window_size"]
    fe_tag = "FE" if snapshot["use_fe"] else "No-FE"
    model_tag = f"{snapshot['model_type'].upper()} + {fe_tag} ({snapshot['feature_dim']}d)"

    cls_color = CLASS_COLORS_BGR.get(pred_cls, (220, 220, 220))
    cv2.putText(
        out,
        f"PRED: {pred_cls.upper()} ({pred_prob:.1f}%)",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        cls_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"Model: {model_tag}  |  Buffer: {buf_sz}/{win_sz}  |  Fall: {fall_prob:.1f}%",
        (14, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (210, 220, 235),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        out,
        f"FPS: {fps:.1f}",
        (w - 135, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (110, 245, 140) if fps >= 20.0 else (0, 200, 255),
        2,
        cv2.LINE_AA,
    )

    if snapshot.get("ground_truth_class"):
        cv2.putText(
            out,
            f"GT: {snapshot['ground_truth_class']}",
            (w - 135, 49),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 200, 225),
            1,
            cv2.LINE_AA,
        )

    if snapshot.get("is_fall_alert"):
        flash_on = int(time.time() * 4) % 2 == 0
        border_color = (30, 30, 255) if flash_on else (0, 120, 255)
        cv2.rectangle(out, (2, 2), (w - 3, h - 3), border_color, 6)
        if snapshot.get("fall_latched") and snapshot.get("fall_latch_frame") is not None:
            peak_pct = float(snapshot.get("fall_latch_prob", 0.0)) * 100.0
            banner_text = f"ALERT: FALL DETECTED! (Frame {snapshot['fall_latch_frame']} | Peak {peak_pct:.1f}%)"
        else:
            banner_text = f"ALERT: FALL DETECTED! ({fall_prob:.1f}%)"

        banner_w = min(max(440, len(banner_text) * 12 + 36), w - 24)
        bx1 = (w - banner_w) // 2
        by1 = bar_h + 10
        cv2.rectangle(out, (bx1, by1), (bx1 + banner_w, by1 + 42), (25, 25, 225), -1)
        cv2.rectangle(out, (bx1, by1), (bx1 + banner_w, by1 + 42), (255, 255, 255), 2)
        cv2.putText(
            out,
            banner_text,
            (bx1 + 16, by1 + 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return out


def encode_jpeg(frame_bgr: np.ndarray, quality: int = 82) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


def make_standby_jpeg(
    title: str = "HAR & FALL DETECTION ENGINE",
    subtitle: str = "Select a source and press Start in the Streamlit dashboard",
    is_error: bool = False,
) -> bytes:
    """Create a valid JPEG placeholder image when stream is idle or errored."""
    w, h = 960, 420
    img = np.full((h, w, 3), (20, 24, 32), dtype=np.uint8)
    accent = (55, 65, 240) if is_error else (235, 165, 65)
    cv2.rectangle(img, (16, 16), (w - 16, h - 16), accent, 2)
    cv2.putText(
        img,
        title,
        (48, h // 2 - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (240, 245, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        subtitle[:90],
        (48, h // 2 + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (180, 195, 215),
        1,
        cv2.LINE_AA,
    )
    return encode_jpeg(img, quality=85)
