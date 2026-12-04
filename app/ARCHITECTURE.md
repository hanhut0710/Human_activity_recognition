# Kiến trúc ứng dụng Demo (`app/`)

Tài liệu này mô tả cấu trúc mới của ứng dụng **Human Activity Recognition & Real-Time Fall Detection Demo** sau khi tái cấu trúc (refactor) nhằm tách biệt rõ ràng từng tầng nghiệp vụ, chia nhỏ từng nhóm API endpoint và tối ưu hóa tốc độ phản hồi thực tế.

---

## 1. Cấu trúc thư mục

```text
app/
├── __init__.py
├── main.py                             # FastAPI entrypoint (khởi tạo app, CORS, lifespan, mount routers)
├── ARCHITECTURE.md                     # Tài liệu kiến trúc (file này)
│
├── api/                                # Tầng HTTP API (chia nhỏ theo từng domain)
│   ├── __init__.py
│   ├── deps.py                         # Dependency Injection (singleton Services, Registry, Engine)
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── stream_schema.py            # Pydantic request model (StartStreamRequest)
│   └── routers/
│       ├── __init__.py
│       ├── health_router.py            # GET /api/health
│       ├── catalog_router.py           # GET /api/catalog/summary, /api/catalog/trials
│       ├── stream_router.py            # POST /api/stream/{start,stop,reset-alert,clear-logs}, GET /telemetry, /video-feed
│       ├── media_router.py             # POST /api/media/upload
│       └── experiment_router.py        # GET /api/experiments/{evaluation,training,tuning,figures/{name}}
│
├── services/                           # Tầng dữ liệu & Caching trong RAM
│   ├── __init__.py
│   ├── catalog_service.py              # Cache metadata checkpoint (.pt) & danh sách trial (CSV)
│   └── experiment_service.py           # Cache kết quả evaluation, training, tuning và whitelist hình ảnh
│
├── engine/                             # Tầng xử lý suy luận thời gian thực (Real-time Inference)
│   ├── __init__.py
│   ├── model_registry.py               # Thread-safe cache cho BiLSTM, YOLO11-Pose, MediaPipe Pose
│   ├── alert_manager.py                # EMA smoothing, đếm hit liên tiếp, Latch Fall Alert đến cuối video
│   ├── renderer.py                     # Vẽ skeleton, HUD trạng thái, encode JPEG & màn hình Standby
│   ├── pose_processor.py               # Online pose estimation & multi-camera skeleton fusion
│   ├── video_sources.py                # Nguồn video: UPFallTrialSource (Fast Hybrid Mode) & OpenCVCaptureSource
│   └── stream_engine.py                # Vòng lặp nền, suy luận không giữ lock, phát MJPEG qua Condition
│
└── ui/                                 # Tầng giao diện Streamlit (chia module + lazy loading)
    ├── __init__.py
    ├── streamlit_app.py                # Entrypoint mỏng (~80 dòng), điều hướng view dạng lazy
    ├── api_client.py                   # HTTP Client dùng requests.Session() (TCP Keep-Alive)
    ├── styles.py                       # CSS giao diện & hiệu ứng banner cảnh báo té ngã
    ├── components/
    │   ├── __init__.py
    │   ├── sidebar.py                  # Thanh chọn model, checkpoint, nguồn video & ngưỡng cảnh báo
    │   ├── charts.py                   # Các hàm dựng biểu đồ Plotly (Probability, Attention, CM, Learning Curves)
    │   └── tables.py                   # Bảng dữ liệu hỗ trợ fallback HTML khi pyarrow xung đột NumPy
    └── views/
        ├── __init__.py
        ├── live_demo_view.py           # View Live Demo (1 fragment duy nhất 0.5s, giữ nguyên thẻ <img> MJPEG)
        ├── evaluation_view.py          # View Evaluation & Ablation Study (chỉ tải khi được chọn)
        └── training_view.py            # View Training & Hyperparameter Tuning (chỉ tải khi được chọn)
```

---

## 2. Danh sách API Endpoints (`app/main.py`)

| Nhóm Router | File | Method | Endpoint | Mô tả |
|---|---|---|---|---|
| **Health** | `health_router.py` | `GET` | `/api/health` | Kiểm tra trạng thái server và stream hiện tại |
| **Catalog** | `catalog_router.py` | `GET` | `/api/catalog/summary` | Trả về 4 tổ hợp model, benchmark, danh sách checkpoint & cấu hình mặc định (đã cache) |
| **Catalog** | `catalog_router.py` | `GET` | `/api/catalog/trials` | Lọc danh sách trial phía server theo `model_type`, `split`, `class_name` |
| **Stream** | `stream_router.py` | `POST` | `/api/stream/start` | Bắt đầu phiên suy luận mới (UP-Fall trial / Webcam / Video file) |
| **Stream** | `stream_router.py` | `POST` | `/api/stream/stop` | Dừng stream hiện tại và reset về trạng thái Standby |
| **Stream** | `stream_router.py` | `POST` | `/api/stream/reset-alert` | Tắt cờ báo động đang được giữ (unlatch) mà không dừng video |
| **Stream** | `stream_router.py` | `POST` | `/api/stream/clear-logs` | Xóa lịch sử log các sự kiện té ngã |
| **Stream** | `stream_router.py` | `GET` | `/api/stream/telemetry` | Lấy trạng thái real-time (FPS, xác suất 7 lớp, attention weights, trạng thái latch, fall logs) |
| **Stream** | `stream_router.py` | `GET` | `/api/stream/video-feed` | Luồng video MJPEG (`multipart/x-mixed-replace`) kèm skeleton & HUD |
| **Media** | `media_router.py` | `POST` | `/api/media/upload` | Upload file video (`.mp4`, `.avi`, `.mov`, `.mkv`) để chạy suy luận |
| **Experiments** | `experiment_router.py` | `GET` | `/api/experiments/evaluation` | Trả về bảng metrics, per-class F1, confusion matrices, attention summary & báo cáo ablation |
| **Experiments** | `experiment_router.py` | `GET` | `/api/experiments/training` | Trả về lịch sử huấn luyện (`train/val loss`, `macro_f1`, `accuracy`, `lr`) của 4 tổ hợp |
| **Experiments** | `experiment_router.py` | `GET` | `/api/experiments/tuning` | Trả về bảng xếp hạng 6 cấu hình hyperparameter tuning |
| **Experiments** | `experiment_router.py` | `GET` | `/api/experiments/figures/{figure_name}` | Trả về file ảnh PNG kết quả thực nghiệm (có kiểm tra whitelist) |

---

## 3. Các tối ưu hóa hiệu năng đã triển khai

1. **Fast Hybrid Mode cho UP-Fall Trial (`video_sources.py`)**:
   - Mặc định đọc trực tiếp `keypoints.npy` đã trích xuất sẵn kết hợp vẽ overlay lên ảnh nền thật từ `Camera1`/`Camera2`, đạt tốc độ phát mượt **22–30 FPS** tức thì thay vì chạy lại 2 model YOLO/MediaPipe mỗi frame.
   - Vẫn hỗ trợ bật tùy chọn `Run Live Pose Detection on Trial` ở sidebar nếu muốn chạy pose detector trực tiếp trên ảnh gốc.
2. **Cache Model trong RAM/VRAM (`model_registry.py`)**:
   - `ModelRegistry` lưu cache các trọng số `BiLSTM`, `YOLO11-Pose` và `MediaPipe Pose`. Việc đổi trial hoặc bấm Start lại không còn phải nạp lại model từ ổ đĩa.
3. **Cache Catalog & Experiment (`catalog_service.py`, `experiment_service.py`)**:
   - Metadata của các file `.pt` được cache theo thời gian chỉnh sửa (`mtime`); file `metadata_all.csv` được nạp một lần vào RAM và lọc trực tiếp phía server qua `/api/catalog/trials`.
4. **Suy luận không giữ Lock (`stream_engine.py`)**:
   - `extract_features()` và forward pass của `BiLSTM` chạy trên bản copy của cửa sổ 36 frame ngoài `threading.Lock`, tránh chặn endpoint `/api/stream/telemetry` khi đang suy luận.
5. **Streaming MJPEG đồng bộ sự kiện (`threading.Condition`)**:
   - `iter_mjpeg_frames()` chỉ gửi khung hình mới khi `_frame_seq` tăng, loại bỏ vòng lặp `sleep(0.03)` gửi trùng frame JPEG cũ.
6. **Streamlit tối ưu mạng & render (`api_client.py`, `live_demo_view.py`, `streamlit_app.py`)**:
   - Tái sử dụng kết nối TCP qua `requests.Session()`.
   - Gộp toàn bộ telemetry vào **1 `@st.fragment(run_every=0.5)` duy nhất** (giảm từ ~8 request/giây xuống 2 request/giây) và giữ thẻ `<img>` MJPEG bên ngoài fragment để video không bị nháy.
   - Dùng `st.radio(..., horizontal=True)` để chuyển view theo cơ chế **lazy loading** (chỉ tải dữ liệu Evaluation/Training khi người dùng mở view đó).
   - Thay toàn bộ `use_container_width=True` (đã deprecated) sang `width="stretch"`.
7. **Cơ chế giữ cờ báo động (`alert_manager.py`)**:
   - Khi xác suất `fall` vượt ngưỡng đủ số lần liên tiếp (`fall_confirm_count`), cờ `FALL DETECTED` sẽ được giữ (`fall_latched=True`) cho đến hết video (hiển thị kèm frame kích hoạt, thời điểm, và đỉnh xác suất `Peak Fall %`), tự reset khi sang lượt phát mới hoặc khi bấm `Reset Alert`.

---

## 4. Hướng dẫn khởi chạy

Mở 2 terminal tại thư mục gốc của project (`Human_activity_recognition/`):

**Terminal 1 — Khởi chạy FastAPI Backend (`app/main.py`):**
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- Tài liệu Swagger UI tự động: `http://localhost:8000/docs`

**Terminal 2 — Khởi chạy Streamlit Frontend:**
```bash
streamlit run app/ui/streamlit_app.py
```
- Giao diện web: `http://localhost:8501`
