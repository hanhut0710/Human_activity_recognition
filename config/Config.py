"""
config/Config.py

Chứa toàn bộ hằng số, cấu hình đường dẫn, cấu hình đặc trưng,
mô hình BiLSTM, huấn luyện và demo phục vụ dự án Human Activity Recognition.
"""

from pathlib import Path

# ==================== ĐƯỜNG DẪN DỰ ÁN ====================
REPO_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = REPO_ROOT / "UP_fall_dataset"
KEYPOINTS_DIR = REPO_ROOT / "keypoints"

MODELS_DIR = REPO_ROOT / "models"
BILSTM_DIR = MODELS_DIR / "BiLSTM"
CHECKPOINT_BILSTM_DIR = BILSTM_DIR / "checkpoint_biLSTM"

# Đảm bảo các thư mục tồn tại
BILSTM_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_BILSTM_DIR.mkdir(parents=True, exist_ok=True)

# ==================== ÁNH XẠ NHÃN & LỚP ====================
ACTIVITY_NAME_MAP = {
    1: 'fall_using_hands',
    2: 'fall_using_knees',
    3: 'back_fall',
    4: 'side_fall',
    5: 'back_fall_chair',
    6: 'walking',
    7: 'standing',
    8: 'sitting',
    9: 'picking_up',
    10: 'jumping',
    11: 'lying',
}

ACTIVITY_MAP = {
    1: 'fall',
    2: 'fall',
    3: 'fall',
    4: 'fall',
    5: 'fall',
    6: 'walking',
    7: 'standing',
    8: 'sitting',
    9: 'picking_up',
    10: 'jumping',
    11: 'lying',
}

CLASSES = [
    'fall',
    'walking',
    'standing',
    'sitting',
    'picking_up',
    'jumping',
    'lying',
]

CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
FALL_CLASS_IDX = CLASS_TO_IDX['fall']

# Chia tập theo Subject ID cố định
SPLIT_SUBJECTS = {
    'train': list(range(1, 13)),   # Subjects 1-12
    'valid': [13, 14, 15],         # Subjects 13-15
    'test': [16, 17],              # Subjects 16-17
}

# ==================== CẤU HÌNH CỬA SỔ THỜI GIAN ====================
TARGET_FPS = 18                    # Tần số frame gốc của UP-Fall
WINDOW_SIZE = 36                   # 36 frames tương đương ~2.0 giây
EVAL_STRIDE = 9                    # 50% overlap khi đánh giá

# Bước trượt thích ứng cho từng lớp ở tập Train nhằm cân bằng số lượng cửa sổ
# Lớp ít frame như picking_up (chỉ ~8.8k frames) dùng stride nhỏ
# Lớp nhiều frame như walking/standing/sitting/lying (~50k frames) dùng stride lớn
TRAIN_STRIDE_BY_CLASS = {
    'picking_up': 4,
    'fall': 6,
    'jumping': 9,
    'walking': 18,
    'standing': 18,
    'sitting': 18,
    'lying': 18,
}

# ==================== CẤU HÌNH FEATURE ENGINEERING ====================
CLIP_COORD_VAL = 5.0               # Ngưỡng kẹp tọa độ chống bùng nổ scale
MIN_KP_CONF = 0.15                 # Ngưỡng tin cậy tối thiểu cho từng khớp

# Khớp tham chiếu
YOLO_JOINTS = {
    'nose': 0, 'left_eye': 1, 'right_eye': 2, 'left_ear': 3, 'right_ear': 4,
    'left_shoulder': 5, 'right_shoulder': 6,
    'left_elbow': 7, 'right_elbow': 8,
    'left_wrist': 9, 'right_wrist': 10,
    'left_hip': 11, 'right_hip': 12,
    'left_knee': 13, 'right_knee': 14,
    'left_ankle': 15, 'right_ankle': 16,
}

MP_JOINTS = {
    'nose': 0,
    'left_shoulder': 11, 'right_shoulder': 12,
    'left_elbow': 13, 'right_elbow': 14,
    'left_wrist': 15, 'right_wrist': 16,
    'left_hip': 23, 'right_hip': 24,
    'left_knee': 25, 'right_knee': 26,
    'left_ankle': 27, 'right_ankle': 28,
}

# Chiều vector đặc trưng GỐC khi KHÔNG dùng Feature Engineering (chỉ [x, y, conf]):
RAW_FEATURE_DIMS = {
    # 34 khớp fused (17 x 2 cam) * 3 = 102
    'yolo': 34 * 3,
    # 66 khớp fused (33 x 2 cam) * 3 = 198
    'mediapipe': 66 * 3,
}

# Chiều vector đặc trưng SAU Feature Engineering:
# Mỗi khớp: [x, y, dx, dy, conf] (5 chiều)
# 4 đặc trưng toàn cục hình học cơ thể x 2 camera = 8 chiều
FEATURE_DIMS = {
    # 34 khớp fused (17 x 2 cam) * 5 + 8 = 178
    'yolo': 34 * 5 + 8,
    # 66 khớp fused (33 x 2 cam) * 5 + 8 = 338
    'mediapipe': 66 * 5 + 8,
}

# ==================== CẤU HÌNH MÔ HÌNH BiLSTM ====================
BILSTM_CONFIG = {
    'hidden_dim': 128,
    'num_layers': 2,
    'dropout': 0.3,
    'bidirectional': True,
    'use_attention': True,
}

# ==================== CẤU HÌNH HUẤN LUYỆN ====================
TRAIN_CONFIG = {
    'batch_size': 64,
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'epochs': 80,
    'patience': 15,
    'max_grad_norm': 1.0,
    'label_smoothing': 0.05,
    'camera_dropout_p': 0.20,       # Xác suất xóa ngẫu nhiên 1 camera để chịu lỗi demo 1 webcam
}

# ==================== CẤU HÌNH DEMO / REAL-TIME ====================
DEMO_CONFIG = {
    'infer_stride': 3,             # Chạy BiLSTM mỗi 3 frame để giảm tải
    'fall_threshold': 0.55,        # Ngưỡng kích hoạt cảnh báo ngã
    'fall_confirm_count': 2,       # Số lần suy luận liên tiếp vượt ngưỡng để xác nhận ngã (chống báo giả)
    'latch_fall_alert': True,      # Giữ cờ báo động đỏ đến cuối video (hoặc tới khi bấm Reset)
    'ema_alpha': 0.40,             # Làm mượt xác suất dự đoán qua thời gian
    'alert_hold_sec': 3.0,         # Thời gian giữ cảnh báo đỏ khi tắt chế độ latch
    'fastapi_port': 8000,
    'streamlit_port': 8501,
}
