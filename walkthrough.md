# Walkthrough: Tích hợp Mô hình & Kết quả Thực nghiệm (Phần Tuấn) vào Demo Real-time (Phần Minh)

## 1. Các thay đổi đã thực hiện

### 1.1. Module nạp Artifacts Thực nghiệm (`results/`)
- **[experiment_loader.py](file:///c:/Users/MINH/Documents/GitHub/Human_activity_recognition/app/engine/experiment_loader.py)** *(Mới)*:
  - Đọc và chuẩn hóa JSON-safe toàn bộ kết quả từ `results/evaluation/`, `results/training/`, và `results/tuning/` (`load_evaluation_bundle`, `load_training_bundle`, `load_tuning_bundle`, `get_combo_benchmark_map`).
  - Bảo vệ đường dẫn hình ảnh PNG qua whitelist `ALLOWED_FIGURES` (`resolve_experiment_figure`), chặn path traversal.

### 1.2. Sửa lỗi tương thích & làm giàu Engine Suy luận
- **[bilstm.py](file:///c:/Users/MINH/Documents/GitHub/Human_activity_recognition/models/BiLSTM/bilstm.py)**:
  - Thêm `_torch_load_compat()` hỗ trợ `weights_only=False` an toàn trên cả PyTorch 2.2 và PyTorch 2.6+.
- **[har_engine.py](file:///c:/Users/MINH/Documents/GitHub/Human_activity_recognition/app/engine/har_engine.py)**:
  - Loại bỏ eager import `ultralytics` ở top-level (thay `from preprocessing.extract_keypoint import ...` bằng `_get_upfall_frame_paths` và `_is_pose_valid` cục bộ) để FastAPI khởi động nhanh và không lỗi `Ultralytics/settings.json` khi chạy `upfall_trial` hoặc `mediapipe`.
  - Sửa bug chuẩn hóa skeleton trong `OnlineCameraProcessor.process_frame()`, `_run_video_capture_loop()`, và `_run_upfall_raw_images()` bằng `normalize_single_frame()` từ [normalize_skeleton.py](file:///c:/Users/MINH/Documents/GitHub/Human_activity_recognition/preprocessing/normalize_skeleton.py), đảm bảo dữ liệu suy luận từ webcam/video/raw dual-cam luôn khớp hệ tọa độ pelvis-centered & shoulder-scaled lúc huấn luyện.
  - Reset đầy đủ `_ema_probs`, `_raw_probs`, `_attn_weights`, `_last_fall_alert_ts`, `_last_fall_log_ts` khi lặp lại (`loop=True`) trên UP-Fall trial.
  - Làm giàu `list_checkpoints()`, `load_bilstm_model()`, `get_available_catalog()`, và `get_telemetry()` với metadata từ checkpoint của Tuấn (`epoch`, `val_macro_f1`, `val_accuracy`, `val_loss`, `training_hyperparameters`) và chỉ số Test benchmark (`Test Acc`, `Test Macro F1`, `Fall F1`, `num_params`).

### 1.3. Mở rộng FastAPI Backend
- **[api.py](file:///c:/Users/MINH/Documents/GitHub/Human_activity_recognition/app/api.py)**:
  - Giữ nguyên toàn bộ endpoint real-time (`/api/start`, `/api/stop`, `/api/video_feed`, `/api/telemetry`, `/api/catalog`, `/api/upload_video`, `/api/clear_logs`, `/api/health`).
  - Bổ sung 4 endpoint read-only:
    - `GET /api/experiments/evaluation`
    - `GET /api/experiments/training`
    - `GET /api/experiments/tuning`
    - `GET /api/experiments/figure/{figure_name}`

### 1.4. Nâng cấp Streamlit Dashboard 3 Tab
- **[streamlit_app.py](file:///c:/Users/MINH/Documents/GitHub/Human_activity_recognition/app/ui/streamlit_app.py)**:
  - **Sidebar**: Mặc định chọn Combo khuyến nghị `YOLO + With FE` (`90.69% Acc`, `89.47% Macro F1`), hiển thị thẻ Benchmark tóm tắt ngay dưới Combo, lọc danh sách checkpoint theo đúng Combo (chỉ hiển thị 4 checkpoint chính thức, loại bỏ lỗi chọn chéo), và mặc định chọn trial chuẩn `sub17_act01_trial02` khi xem `test` split.
  - **Tab 1 — `🎥 Real-time Demo`**: Giữ `<img src=".../api/video_feed">` bên ngoài `@st.fragment` để giữ $\ge 20$ FPS; hiển thị trạng thái `Loaded | Epoch | Val F1 | Test F1 | lr=0.003` cùng biểu đồ 7 lớp, Temporal Attention và Fall Event Log.
  - **Tab 2 — `📊 Evaluation & Ablation (4 Combos)`**: KPI cards, bảng & biểu đồ so sánh 4 Combo, Per-Class F1 7 lớp, Confusion Matrix 7×7 tương tác + ảnh 2×2, Temporal Attention Alignment vs Motion Peak, và toàn văn `ablation_analysis.md`.
  - **Tab 3 — `⚙️ Training & Hyperparameter Tuning`**: Xếp hạng 6 cấu hình Tuning (nổi bật `cfg3_lr_3e3` đạt `72.99%` Mean Val Macro F1) và biểu đồ Learning Curves tương tác cho cả 4 Combo.
  - Bổ sung helper `render_table()` tự động fallback sang bảng HTML thoát XSS (`html.escape`) khi `pyarrow` xung đột với `numpy==1.26.4` trong `.venv`.

### 1.5. Bộ kiểm thử Tích hợp
- **[test_demo_integration.py](file:///c:/Users/MINH/Documents/GitHub/Human_activity_recognition/tests/test_demo_integration.py)** *(Mới)*: Kiểm chứng import sạch không kéo `ultralytics`, nạp đủ 4 checkpoint chính thức, đối chiếu xác suất online vs offline evaluation trên `sub17_act01_trial02`, kiểm tra chuẩn hóa tọa độ, và test toàn bộ FastAPI endpoints qua `TestClient`.

---

## 2. Kết quả Kiểm thử & Xác minh

| Hạng mục kiểm thử | Lệnh chạy | Kết quả |
| :--- | :--- | :--- |
| Compile cú pháp toàn bộ module | `.venv\Scripts\python.exe -m py_compile ...` | **Pass** (exit code 0) |
| Kiểm thử nạp 4 checkpoint + roundtrip | `load_checkpoint()` trên 6 file `.pt` trong `checkpoint_biLSTM/` | **Pass** (khớp `178/102/338/198` dims) |
| Bộ test tích hợp `tests/test_demo_integration.py` | `.venv\Scripts\python.exe -m unittest tests/test_demo_integration.py -v` | **5/5 Pass** (`1.382s`) |
| Probe FastAPI sống (`uvicorn`) trên cổng 8019 | `/api/catalog`, `/api/experiments/*`, `/api/start`, `/api/telemetry`, `/api/stop` | **Pass** (`best_bilstm_yolo_fe.pt`, `loaded: True`, `buf: 36`, `pred: fall`, `fall_prob: 0.9707`) |
| Kiểm thử giao diện `Streamlit AppTest` kết nối FastAPI | `AppTest.from_file('app/ui/streamlit_app.py').run()` | **Pass** (`0` exceptions, `3` tabs, `7` selectboxes, `12` metrics) |

---

## 3. Cách chạy Demo trên máy Local

Mở 2 terminal tại thư mục gốc dự án:

**Terminal 1 — Khởi động FastAPI Backend:**
```powershell
.venv\Scripts\uvicorn.exe app.api:app --host 0.0.0.0 --port 8000
```

**Terminal 2 — Khởi động Streamlit Frontend:**
```powershell
.venv\Scripts\streamlit.exe run app/ui/streamlit_app.py --server.port 8501
```

Sau đó truy cập `http://localhost:8501` trên trình duyệt.
