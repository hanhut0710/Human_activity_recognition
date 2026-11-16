# HƯỚNG DẪN BÀN GIAO KỸ THUẬT (HANDOVER DOCUMENT)
**Dự án:** Human Activity Recognition & Fall Detection (UP-Fall Dataset)  
**Phân công:**
- **Tuấn:** Huấn luyện mô hình (Training), Tinh chỉnh siêu tham số và Thực nghiệm đánh giá (Evaluation & Ablation Study trên 4 tổ hợp mô hình).
- **Minh:** Xây dựng ứng dụng Demo Real-time bằng FastAPI (Backend) và Streamlit (Frontend). yes sir

---

## 1. CẤU TRÚC THƯ MỤC CHUẨN

```text
Human_activity_recognition/
├── config/
│   └── Config.py                         # Cấu hình tập trung (Classes, Window, RAW_FEATURE_DIMS, FEATURE_DIMS, Paths)
├── preprocessing/
│   ├── extract_keypoint.py               # Trích xuất keypoints offline
│   ├── feature_engineering.py            # HÀM DÙNG CHUNG: extract_features(use_fe=True|False) & find_fall_motion_peak()
│   └── har_dataset.py                    # PyTorch HARDataset(use_fe=True|False): Sliding window, Camera dropout, lọc đỉnh ngã
├── models/
│   └── BiLSTM/
│       ├── bilstm.py                     # HARBiLSTM + Temporal Attention + build_model(use_fe) + save/load_checkpoint()
│       └── checkpoint_biLSTM/            # Nơi lưu trữ các file trọng số .pt của 4 tổ hợp thực nghiệm
├── training/                             # (Tuấn phụ trách)
│   ├── train.py                          # Script huấn luyện (hỗ trợ --model_type yolo|mediapipe --use_fe 0|1)
│   └── evaluate.py                       # Script tính metrics, so sánh 4 combo & vẽ confusion matrix trên tập test
└── app/                                  # (Minh phụ trách)
    ├── engine/
    │   └── har_engine.py                 # Pipeline suy luận online: Video -> Pose -> extract_features -> BiLSTM
    ├── api.py                            # FastAPI Backend (MJPEG video stream + Telemetry API)
    └── ui/
        └── streamlit_app.py              # Streamlit Web Dashboard
```

---

## 2. BÀN GIAO CHO TUẤN (TRAINING, EVALUATION & ABLATION STUDY 4 COMBO)

### 2.1. Thiết kế Thực nghiệm: 4 Tổ hợp Mô hình (2 Backbone $\times$ Không có FE / Có FE)

Để báo cáo chứng minh rõ hiệu quả của cả **Pose Backbone** lẫn bước **Feature Engineering (FE)**, Tuấn cần huấn luyện và đánh giá **4 tổ hợp (4 Combos)** bằng cách bật/tắt cờ `use_fe` đã được tích hợp sẵn trong `HARDataset` và `build_model`:

| Mã Thực Nghiệm | Pose Backbone | Chế độ Feature Engineering (`use_fe`) | Chiều đặc trưng ($F_{\text{in}}$) | Đặc điểm xử lý dữ liệu & đầu vào | File Checkpoint lưu tại `checkpoint_biLSTM/` |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Combo 1** *(Baseline YOLO)* | `yolo` | `use_fe=False` *(Không có FE)* | **102** $(34 \times 3)$ | - Chỉ dùng tọa độ tĩnh `[x, y, conf]` gốc từ `.npy`.<br/>- Còn hiện tượng **Scale Explosion** (tọa độ vọt lên > 1000 khi người nằm nghiêng).<br/>- Không có vận tốc, không có góc nghiêng thân.<br/>- Không lọc cửa sổ tĩnh ở cuối trial `fall`. | `best_bilstm_yolo_no_fe.pt` |
| **Combo 2** *(Proposed YOLO)* | `yolo` | `use_fe=True` *(Có FE)* | **178** $(34 \times 5 + 8)$ | - Đã sửa lỗi **Scale Explosion** (`rectify_single_camera`, kẹp biên $[-5, 5]$).<br/>- Thêm vận tốc khớp $(\Delta x, \Delta y)$ + 8 đặc trưng hình học cơ thể (góc nghiêng thân, tốc độ góc, tỉ lệ khung bao, tốc độ rơi trọng tâm).<br/>- Dùng `find_fall_motion_peak()` lọc bỏ các cửa sổ nằm bất động ở cuối trial `fall`. | `best_bilstm_yolo_fe.pt` *(và copy thành `best_bilstm_yolo.pt` cho Minh demo)* |
| **Combo 3** *(Baseline MP)* | `mediapipe` | `use_fe=False` *(Không có FE)* | **198** $(66 \times 3)$ | - Chỉ dùng tọa độ tĩnh `[x, y, visibility]` gốc của 66 khớp (33 Cam1 + 33 Cam2).<br/>- Còn hiện tượng **Scale Explosion** (lên tới 5835.7) và không lọc cửa sổ tĩnh cuối trial `fall`. | `best_bilstm_mediapipe_no_fe.pt` |
| **Combo 4** *(Proposed MP)* | `mediapipe` | `use_fe=True` *(Có FE)* | **338** $(66 \times 5 + 8)$ | - Đã khử Scale Explosion, ghép vận tốc $(\Delta x, \Delta y)$ cho 66 khớp + 8 đặc trưng hình học cơ thể.<br/>- Lọc cửa sổ ngã quanh đỉnh vận tốc `find_fall_motion_peak()`. | `best_bilstm_mediapipe_fe.pt` *(và copy thành `best_bilstm_mediapipe.pt` cho Minh demo)* |

---

### 2.2. Cách nạp dữ liệu huấn luyện (Hỗ trợ cả `use_fe=False` và `use_fe=True`)
Class `HARDataset` và `build_model` tự động điều chỉnh kích thước tensor và logic tiền xử lý chỉ qua tham số `model_type` và `use_fe`:

```python
from torch.utils.data import DataLoader
from preprocessing.har_dataset import HARDataset
from models.BiLSTM.bilstm import build_model, save_checkpoint
from config.Config import TRAIN_CONFIG, CHECKPOINT_BILSTM_DIR
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

# Ví dụ cấu hình chạy 1 trong 4 combo:
model_type = 'yolo'   # 'yolo' hoặc 'mediapipe'
use_fe = True         # True (Có FE: 178/338 chiều) hoặc False (Không có FE: 102/198 chiều)

# 1. Nạp Dataset
train_dataset = HARDataset(split='train', model_type=model_type, use_fe=use_fe, augment=True)
val_dataset   = HARDataset(split='valid', model_type=model_type, use_fe=use_fe, augment=False)

train_loader = DataLoader(train_dataset, batch_size=TRAIN_CONFIG['batch_size'], shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset, batch_size=TRAIN_CONFIG['batch_size'], shuffle=False, num_workers=0)

# 2. Khởi tạo Model tương ứng với (model_type, use_fe)
model = build_model(model_type=model_type, use_fe=use_fe).to(device)

# Mỗi batch trả về 3 tensor:
# x: (Batch, Window_Size=36, F_in) float32 -> F_in tự động là 102/178 (YOLO) hoặc 198/338 (MP)
# y: (Batch,) int64 (0..6)
# mask: (Batch, Window_Size=36) bool
for x, y, mask in train_loader:
    logits, attn_weights = model(x.to(device), mask=mask.to(device))
    ...

# 3. Lưu Checkpoint khi đạt Best Validation Macro F1:
fe_tag = "fe" if use_fe else "no_fe"
ckpt_path = CHECKPOINT_BILSTM_DIR / f"best_bilstm_{model_type}_{fe_tag}.pt"
save_checkpoint(
    model=model,
    path=ckpt_path,
    model_type=model_type,
    use_fe=use_fe,
    window_size=36,
    extra_meta={'val_macro_f1': best_val_f1, 'epoch': best_epoch}
)
```

---

### 2.3. Sự khác biệt kỳ vọng giữa "Không có FE" và "Có FE" (Để Tuấn phân tích trong báo cáo)

Khi chạy thực nghiệm cả 4 combo, Tuấn cần quan sát và phân tích **4 điểm khác biệt cốt lõi** sau:

1. **Độ ổn định của hàm Loss khi huấn luyện (Training Stability):**
   - **Không có FE (`use_fe=False`):** Do 470/541 trials có các frame người quay nghiêng làm khoảng cách 2 vai $\to 0$, tọa độ $(x, y)$ bị vọt lên hàng nghìn (`2533` ở YOLO, `5835` ở MediaPipe). Điều này làm đường cong `Train/Val Loss` của bản `no_fe` bị dao động mạnh (spike), hội tụ chậm và phụ thuộc nặng vào Gradient Clipping.
   - **Có FE (`use_fe=True`):** Nhờ `rectify_single_camera` chuẩn hóa lại theo chiều dài thân (`torso_len`) và kẹp biên $[-5, 5]$, dữ liệu đầu vào hoàn toàn sạch, giúp đường Loss giảm mượt và hội tụ nhanh hơn.
2. **Giảm nhầm lẫn giữa lớp `fall` (Ngã) và `lying` (Nằm yên) trên Confusion Matrix:**
   - **Không có FE (`use_fe=False`):**
     - Thứ nhất, toàn bộ các cửa sổ ở nửa cuối trial `fall` (khi người đã ngã xong và nằm bất động trên đệm từ giây thứ 5 đến giây thứ 10) vẫn bị cắt và gán nhãn là `fall`.
     - Thứ hai, đầu vào chỉ có tọa độ tĩnh $[x, y]$ mà không có vận tốc $(\Delta x, \Delta y)$.
     - $\rightarrow$ Hệ quả: Mô hình `no_fe` bị nhầm lẫn nặng giữa 2 lớp `fall` và `lying` (False Positive cao khi người đang nằm nghỉ, hoặc Recall của `fall` giảm).
   - **Có FE (`use_fe=True`):**
     - Hàm `find_fall_motion_peak()` chỉ giữ lại các cửa sổ quanh đỉnh va chạm $[t_{\text{peak}} - 25, t_{\text{peak}} + 20]$ lúc train, kết hợp với vận tốc rơi $(\Delta x, \Delta y)$ và tốc độ xoay trục cơ thể ($\Delta \theta$).
     - $\rightarrow$ Mô hình phân biệt rõ ràng giữa **"đang rơi/ngã xuống" (`fall`)** và **"đang nằm yên" (`lying`)**.
3. **Giảm nhầm lẫn giữa `fall` (Ngã) và `picking_up` (Cúi nhặt đồ) / `sitting` (Ngồi xuống):**
   - Khi cúi nhặt đồ, đầu và vai cũng hạ thấp giống như ngã, nhưng **tỉ lệ khung bao (`aspect_ratio`)**, **góc nghiêng trục vai-hông (`orientation_angle`)** và **tốc độ góc (`angular_velocity`)** trong bộ 8 đặc trưng hình học cơ thể của bản `use_fe=True` giúp tách bạch rõ hành động cúi người có kiểm soát và cú ngã mất thăng bằng.
4. **So sánh giữa YOLO + BiLSTM và MediaPipe + BiLSTM:**
   - **YOLO (`yolo11m-pose`):** Có `fused_valid_ratio = 92.91%` (cao hơn hẳn MediaPipe `80.62%`, đặc biệt ở lớp `walking` và các pha ngã khó nhờ Rotation TTA hoạt động ổn định trên cả 2 camera) và số chiều đặc trưng gọn hơn ($178$ vs $338$), do đó thường đạt **Macro F1** và **Fall Recall** ổn định hơn, ít overfitting hơn trên tập Test (Subject 16–17).

---

### 2.4. Danh sách nhiệm vụ & Sản phẩm bàn giao của Tuấn

1. **Viết `training/train.py`:**
   - Hỗ trợ chạy bằng dòng lệnh cho cả 4 combo:
     ```bash
     python training/train.py --model_type yolo --use_fe 0
     python training/train.py --model_type yolo --use_fe 1
     python training/train.py --model_type mediapipe --use_fe 0
     python training/train.py --model_type mediapipe --use_fe 1
     ```
   - Dùng `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR`.
   - Dùng `nn.CrossEntropyLoss(label_smoothing=0.05)` (có thể kết hợp `class_weights`).
   - Áp dụng `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
   - Early Stopping theo **Validation Macro F1** (`patience = 15`).
   - Xuất biểu đồ Learning Curves (`Loss`, `Accuracy`, `Macro F1` trên `train` và `valid`) cho cả 4 combo.
2. **Viết `training/evaluate.py`:**
   - Đánh giá cả 4 file checkpoint trên tập `split='test'` (Subject 16, 17).
   - Xuất **Bảng tổng hợp so sánh 4 Combo** gồm các chỉ số:
     - `Overall Accuracy (%)`
     - `Macro Precision (%)`, `Macro Recall (%)`, `Macro F1-Score (%)`
     - `Fall Precision (%)`, `Fall Recall / Sensitivity (%)`, `Fall F1-Score (%)`
   - Vẽ **4 hình Confusion Matrix (7x7)** tương ứng với 4 combo để đặt cạnh nhau trong báo cáo.
   - Vẽ 1 biểu đồ minh họa trọng số `attn_weights` ($\alpha_t$) của BiLSTM đạt đỉnh trùng khớp với mốc `find_fall_motion_peak()` trên 1 trial ngã của tập Test.


**Lưu ý:** Mỗi bài thực nghiệm phải có tạo riêng 1 file .ipynb trong /notebook ví dụ " BiLSTM-yolo-without-fe.ipynb"

---

## 3. BÀN GIAO CHO MINH (DEMO FASTAPI + STREAMLIT)

### 3.1. Nguyên tắc cốt lõi để giữ tốc độ Real-time $\ge 20$ FPS
- **FastAPI chạy nền:** Đọc video/webcam $\rightarrow$ Pose Detection $\rightarrow$ Tracker $\rightarrow$ BiLSTM $\rightarrow$ Render Skeleton lên ảnh và xuất stream dạng **MJPEG Stream** (`/video_feed`).
- **Streamlit chỉ hiển thị:** Nhúng luồng video từ FastAPI bằng thẻ `<img src="http://localhost:8000/video_feed"/>` và gọi API nhẹ `/telemetry` mỗi 0.25s để cập nhật biểu đồ thanh xác suất 7 lớp, tuyệt đối không gửi frame ảnh qua lại giữa Streamlit và FastAPI.

### 3.2. Cách nạp mô hình & Tiền xử lý trực tiếp từ Video
Hàm `load_checkpoint()` tự động đọc cả cờ `use_fe` và `model_type` đã lưu trong file `.pt`:

```python
import collections
import numpy as np
import torch
from models.BiLSTM.bilstm import load_checkpoint
from preprocessing.feature_engineering import extract_features
from config.Config import CHECKPOINT_BILSTM_DIR

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Nạp model tự động nhận cấu hình (hỗ trợ mọi file .pt từ Tuấn)
ckpt_path = CHECKPOINT_BILSTM_DIR / "best_bilstm_yolo_fe.pt"
model, meta = load_checkpoint(ckpt_path, device=device)
window_size = meta['window_size']          # 36
model_type  = meta['model_type']           # 'yolo' hoặc 'mediapipe'
use_fe      = meta.get('use_fe', True)     # True hoặc False

# 2. Ring Buffer lưu trữ 36 frames gần nhất
# Mỗi phần tử trong buffer là 1 frame fused keypoints shape (34, 3) cho YOLO hoặc (66, 3) cho MP
pose_buffer = collections.deque(maxlen=window_size)

# 3. Khi nhận frame mới từ Webcam / Video:
# (Sau khi đã qua pose detector, online tracker và normalize_skeleton)
# pose_frame: mảng (34, 3) chứa tọa độ chuẩn hóa pelvis & shoulder [x, y, conf]
# Nếu chỉ có 1 webcam: điền 17 khớp của webcam vào nửa đầu, 17 khớp còn lại gán 0
pose_buffer.append(pose_frame)

# 4. Khi buffer đã đủ window_size frames, chạy dự đoán:
if len(pose_buffer) == window_size:
    fused_window = np.array(pose_buffer)  # (36, 34, 3)
    feats = extract_features(
        fused_window,
        model_type=model_type,
        use_fe=use_fe,
    )  # (36, 178) nếu use_fe=True, hoặc (36, 102) nếu use_fe=False

    x_tensor = torch.from_numpy(feats).unsqueeze(0).float().to(device)  # (1, 36, F_in)
    with torch.no_grad():
        logits, _ = model(x_tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    fall_prob = probs[0]  # Xác suất lớp Fall
    if fall_prob >= 0.55:
        print("🚨 CẢNH BÁO: PHÁT HIỆN TÉ NGÃ!")
```

### 3.3. Các Endpoint tối thiểu của FastAPI (`app/api.py`)
1. `POST /api/start`: Nhận cấu hình nguồn video (`webcam`, `file`, hoặc `upfall_trial`), khởi động thread xử lý.
2. `GET /api/video_feed`: Trả về `StreamingResponse` chứa các frame JPEG liên tục.
3. `GET /api/telemetry`: Trả về JSON chứa FPS, xác suất 7 lớp, và cờ `is_fall_alert`.
4. `POST /api/stop`: Dừng camera.

### 3.4. Streamlit Dashboard (`app/ui/streamlit_app.py`)
- Cột bên trái: `<img src="http://localhost:8000/api/video_feed" width="100%">` kèm banner đỏ nhấp nháy khi `is_fall_alert == True`.
- Cột bên phải: Biểu đồ cột ngang (Horizontal Bar Chart) hiển thị xác suất 7 hành động và bảng Log ghi nhận thời gian từng cú ngã.

---

## 4. BẢNG TÓM TẮT THÔNG SỐ KỸ THUẬT 4 COMBO

| Thông số | YOLO (No FE) | YOLO (With FE) | MediaPipe (No FE) | MediaPipe (With FE) |
| :--- | :---: | :---: | :---: | :---: |
| **Tham số khởi tạo** | `model_type='yolo'`, `use_fe=False` | `model_type='yolo'`, `use_fe=True` | `model_type='mediapipe'`, `use_fe=False` | `model_type='mediapipe'`, `use_fe=True` |
| **Số khớp Fused** | 34 (17 $\times$ 2 cam) | 34 (17 $\times$ 2 cam) | 66 (33 $\times$ 2 cam) | 66 (33 $\times$ 2 cam) |
| **Độ dài cửa sổ ($T$)** | 36 frames (~2.0s) | 36 frames (~2.0s) | 36 frames (~2.0s) | 36 frames (~2.0s) |
| **Chiều đặc trưng ($F_{\text{in}}$)** | **102** $(34 \times 3)$ | **178** $(34 \times 5 + 8)$ | **198** $(66 \times 3)$ | **338** $(66 \times 5 + 8)$ |
| **Khử Scale Explosion** | Không | Có (`rectify_single_camera`) | Không | Có (`rectify_single_camera`) |
| **Lọc cửa sổ tĩnh `fall`** | Không | Có (`find_fall_motion_peak`) | Không | Có (`find_fall_motion_peak`) |
| **BiLSTM Hidden Dim** | 128 ($\times 2 = 256$) | 128 ($\times 2 = 256$) | 128 ($\times 2 = 256$) | 128 ($\times 2 = 256$) |
| **Tên file Checkpoint** | `best_bilstm_yolo_no_fe.pt` | `best_bilstm_yolo_fe.pt` | `best_bilstm_mediapipe_no_fe.pt` | `best_bilstm_mediapipe_fe.pt` |
