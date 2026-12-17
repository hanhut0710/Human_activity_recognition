# Human Activity Recognition & Real-Time Fall Detection

Hệ thống nhận dạng hành vi con người (Human Activity Recognition — HAR) và phát hiện té ngã thời gian thực từ dữ liệu khung xương (skeleton) đa camera trên bộ dữ liệu **UP-Fall**.

## 1. Giới thiệu dự án

- **Bài toán**: Phân loại **7 lớp hành vi** (`fall`, `walking`, `standing`, `sitting`, `picking_up`, `jumping`, `lying`) theo chuỗi thời gian (cửa sổ 36 frames) và kích hoạt cảnh báo té ngã thời gian thực.
- **Nguồn dữ liệu**:
  1. **UP-Fall Detection dataset (Nguồn chính thức)**: https://sites.google.com/up.edu.mx/har-up/
  2. **UP-Fall Detection dataset (Đã qua xử lý)**: https://github.com/hanhut0710/UP-Fall-Dataset-Processed
- **Pipeline xử lý**:
  1. **Pose Estimation**: Trích xuất tọa độ khớp xương từ 2 góc camera (`Camera1`, `Camera2`) bằng **YOLO11-Pose** (17 khớp) hoặc **MediaPipe Pose** (33 khớp).
  2. **Multi-Camera Fusion & Feature Engineering (FE)**: Chuẩn hóa tọa độ theo tỷ lệ thân người, hợp nhất khung xương đa góc nhìn và trích xuất các đặc trưng động học (vận tốc, gia tốc, góc nghiêng thân người, góc khớp, tỉ lệ khung bao...).
  3. **Phân loại chuỗi thời gian**: Mô hình **BiLSTM kết hợp Temporal Attention** học trọng số chú ý tại các khung hình quan trọng (như khoảnh khắc té ngã).
  4. **Ứng dụng Demo thời gian thực**: Backend **FastAPI** (`app/main.py`) + Frontend **Streamlit** (`app/ui/streamlit_app.py`) hỗ trợ phát UP-Fall trial, video file, webcam, hiển thị xác suất 7 lớp, biểu đồ Temporal Attention và cơ chế giữ cờ cảnh báo té ngã.
- **Chia dữ liệu theo đối tượng (Subject-Disjoint Split)**:
  - **Train**: Subjects 1–12
  - **Validation**: Subjects 13–15
  - **Test**: Subjects 16–17 (3,501 cửa sổ hoàn toàn chưa từng thấy trong quá trình huấn luyện)

---

## 2. Cấu trúc mã nguồn (Source Code)

```text
Human_activity_recognition/
├── config/                 # Cấu hình tập trung (Config.py: 7 lớp, đường dẫn, siêu tham số, cấu hình demo)
├── download_dataset/       # Script tải và giải nén bộ dữ liệu UP-Fall
├── preprocessing/          # Trích xuất keypoints (YOLO11-Pose / MediaPipe), multi-camera fusion & Feature Engineering
├── models/                 # Kiến trúc mạng BiLSTM + Temporal Attention & thư mục lưu checkpoints (.pt)
├── training/               # Dataset, script huấn luyện (train.py), tinh chỉnh siêu tham số và đánh giá (evaluate.py)
├── experiment/             # Các thử nghiệm bổ sung và phân tích thực nghiệm
├── utils/                  # Các hàm tiện ích dùng chung
├── app/                    # Ứng dụng Demo (FastAPI routers, cached services, real-time engine & Streamlit UI)
│                           # -> Xem chi tiết tại: app/ARCHITECTURE.md
├── results/                # Lưu kết quả tuning, lịch sử training, bảng metrics, confusion matrices & biểu đồ
├── tests/                  # Kiểm thử các thành phần của hệ thống
├── notebook/               # Jupyter notebooks phục vụ khám phá dữ liệu & thử nghiệm
└── requirements.txt        # Danh sách thư viện Python phụ thuộc
```

---

## 3. Kết quả huấn luyện & đánh giá của 4 tổ hợp (Combos)

Thực nghiệm so sánh **4 tổ hợp** giữa 2 bộ trích xuất khung xương (**YOLO11-Pose** vs. **MediaPipe**) và 2 chế độ đầu vào (**No FE** — chỉ dùng tọa độ gốc vs. **With FE** — bổ sung đặc trưng động học & hình học) trên tập Test (**3,501 mẫu**, Subjects 16–17):

### 3.1. Bảng tổng hợp các chỉ số chính

| Combo | Input Dim | Params | Best Epoch | Val Macro F1 (%) | Test Accuracy (%) | Test Macro F1 (%) | Fall Precision (%) | Fall Recall (%) | Fall F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **★ YOLO (With FE)** | 178 | 716,039 | 20 | **79.25** | **90.69** | **89.47** | 71.62 | 76.97 | 74.20 |
| **YOLO (No FE)** | 102 | 706,311 | 11 | 70.36 | 81.55 | 75.48 | **72.01** | **84.85** | **77.90** |
| **MediaPipe (With FE)** | 338 | 736,519 | 15 | 70.92 | 80.49 | 76.01 | 58.32 | 66.18 | 62.00 |
| **MediaPipe (No FE)** | 198 | 718,599 | 21 | 70.16 | 73.01 | 67.22 | 54.37 | 68.46 | 60.61 |

### 3.2. F1-Score chi tiết theo từng lớp trên tập Test (%)

| Lớp hành vi (Support) | YOLO (With FE) | YOLO (No FE) | MediaPipe (With FE) | MediaPipe (No FE) |
| :--- | :---: | :---: | :---: | :---: |
| `fall` (482) | 74.20 | **77.90** | 62.00 | 60.61 |
| `walking` (661) | 96.37 | **97.38** | 95.15 | 96.74 |
| `standing` (645) | **97.95** | 68.60 | 81.03 | 60.96 |
| `sitting` (658) | 99.47 | **99.62** | 99.55 | 99.40 |
| `picking_up` (88) | **84.21** | 33.25 | 58.23 | 22.96 |
| `jumping` (320) | **94.23** | 69.65 | 68.01 | 64.14 |
| `lying` (647) | 79.87 | **81.95** | 68.07 | 65.72 |

### 3.3. Nhận xét chính

- **YOLO (With FE)** là mô hình tốt nhất tổng thể, đạt **90.69% Overall Accuracy** và **89.47% Macro F1** trên tập Test (Subjects 16–17).
- **Tác động của Feature Engineering**: Bổ sung đặc trưng động học & hình học giúp **Macro F1** tăng mạnh ở cả hai bộ pose (**+13.99%** với YOLO và **+8.79%** với MediaPipe), đặc biệt cải thiện vượt bậc các hành vi khó phân biệt như `picking_up` (33.25% → **84.21%**), `standing` (68.60% → **97.95%**) và `jumping` (69.65% → **94.23%**).
- **So sánh Pose Estimator**: **YOLO11-Pose** vượt trội rõ rệt so với **MediaPipe** ở cả 2 chế độ No FE và With FE (đặc biệt trên lớp `fall` với Fall F1 cao hơn ~12–17%).
