# Phân tích Ablation Study — 4 Tổ hợp Mô hình BiLSTM + Temporal Attention (UP-Fall Dataset)

Tài liệu này phân tích định lượng và định tính kết quả thực nghiệm của **4 tổ hợp mô hình** (2 Pose Backbones $\times$ 2 chế độ Feature Engineering) được huấn luyện với cùng một cấu hình siêu tham số cố định (chọn trên tập Validation), cùng bộ chia Subject-based Split (Train: Subject 1–12; Valid: Subject 13–15; Test: Subject 16–17), và đánh giá trên cùng **3.501 cửa sổ trượt (sliding windows)** hoàn toàn khớp nhau của tập Test.

---

## 1. Bảng Tổng hợp Kết quả Thực nghiệm (Test Split — Subjects 16–17)

| Combo | Mô hình | $F_{\text{in}}$ | Tham số | Best Epoch | Val Macro F1 (%) | Test Acc (%) | Macro Prec (%) | Macro Rec (%) | Macro F1 (%) | Fall Prec (%) | Fall Rec (%) | Fall F1 (%) | Thời gian Train (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **YOLO (No FE)** | 102 | 706,311 | 11 / 26 | 70.36 | 81.55 | 78.82 | 78.74 | 75.48 | **72.01** | **84.85** | **77.90** | 87.8 |
| **2** | **YOLO (With FE)** | 178 | 716,039 | 20 / 35 | **79.25** | **90.69** | **91.89** | **87.83** | **89.47** | 71.62 | 76.97 | 74.20 | 103.9 |
| **3** | **MediaPipe (No FE)** | 198 | 718,599 | 21 / 36 | 70.16 | 73.01 | 73.12 | 70.54 | 67.22 | 54.37 | 68.46 | 60.61 | 165.2 |
| **4** | **MediaPipe (With FE)** | 338 | 736,519 | 15 / 30 | 70.92 | 80.49 | 77.49 | 77.61 | 76.01 | 58.32 | 66.18 | 62.00 | 109.6 |

*Nguồn số liệu:* `results/evaluation/metrics_comparison.csv`, `results/evaluation/per_class_metrics.csv`, và `results/training/*/training_summary.json`. Toàn bộ chỉ số phân loại sử dụng `argmax` trên 7 lớp (không áp dụng ngưỡng Demo `0.55`).

---

## 2. Phân tích 4 Phép So sánh Ablation (Chênh lệch theo Percentage Points — pp)

| Phép so sánh ($A$ vs $B$) | $\Delta$ Overall Acc (pp) | $\Delta$ Macro F1 (pp) | $\Delta$ Fall Prec (pp) | $\Delta$ Fall Rec (pp) | $\Delta$ Fall F1 (pp) | $\Delta$ Tham số |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO FE vs YOLO No FE** | **+9.14** | **+13.99** | -0.39 | -7.88 | -3.70 | +9,728 |
| **MediaPipe FE vs MediaPipe No FE** | **+7.48** | **+8.79** | **+3.95** | -2.28 | **+1.40** | +17,920 |
| **YOLO No FE vs MediaPipe No FE** | **+8.54** | **+8.26** | **+17.64** | **+16.39** | **+17.30** | -12,288 |
| **YOLO FE vs MediaPipe FE** | **+10.20** | **+13.47** | **+13.30** | **+10.79** | **+12.20** | -20,480 |

### 2.1. YOLO (With FE) vs YOLO (No FE)
- **Hiệu năng tổng thể tăng vọt:** Feature Engineering giúp Test Macro F1 tăng **+13.99 pp** (`75.48%` → `89.47%`) và Overall Accuracy tăng **+9.14 pp** (`81.55%` → `90.69%`). Validation Macro F1 cũng tăng tương ứng **+8.89 pp** (`70.36%` → `79.25%`).
- **Đóng góp chính theo từng lớp:**
  - `picking_up`: F1 tăng từ `33.25%` → `84.21%` (**+50.96 pp**); Precision tăng từ `21.36%` → `100.00%` vì lỗi nhầm `standing → picking_up` giảm hoàn toàn từ **220 cửa sổ** xuống **0 cửa sổ**.
  - `standing`: F1 tăng từ `68.60%` → `97.95%` (**+29.35 pp**, Recall đạt `100.00%`).
  - `jumping`: F1 tăng từ `69.65%` → `94.23%` (**+24.58 pp**); lỗi nhầm `jumping → standing` giảm từ **147 cửa sổ** xuống **0 cửa sổ** nhờ tín hiệu vận tốc đứng và vận tốc khớp.
- **Sự đánh đổi trên chỉ số Fall ở mức cửa sổ:** Dù tổng thể vượt trội, **Fall Recall giảm -7.88 pp** (`84.85%` → `76.97%`), **Fall Precision giảm nhẹ -0.39 pp** (`72.01%` → `71.62%`), dẫn đến **Fall F1 giảm -3.70 pp** (`77.90%` → `74.20%`). Nguyên nhân cốt lõi được chứng minh ở Mục 3.4: trên tập Test chưa lọc, các đoạn nằm bất động ở nửa cuối trial ngã vẫn mang nhãn `fall`, và mô hình FE (vốn đã được lọc bỏ các đoạn tĩnh này lúc train) phân loại chúng thành `lying` (`fall → lying` tăng từ 66 lên 103 cửa sổ).

### 2.2. MediaPipe (With FE) vs MediaPipe (No FE)
- **Cải thiện rõ rệt trên Macro F1 & Fall F1:** Test Macro F1 tăng **+8.79 pp** (`67.22%` → `76.01%`), Overall Accuracy tăng **+7.48 pp** (`73.01%` → `80.49%`), Fall Precision tăng **+3.95 pp** (`54.37%` → `58.32%`), và Fall F1 tăng **+1.40 pp** (`60.61%` → `62.00%`).
- **Tương đồng hiện tượng Fall Recall:** Fall Recall giảm nhẹ **-2.28 pp** (`68.46%` → `66.18%`) theo đúng cùng cơ chế post-fall static lying (`fall → lying` tăng từ 148 lên 158 cửa sổ), trong khi lỗi báo giả `lying → fall` giảm từ **255** xuống **227** cửa sổ.
- **Lớp cải thiện mạnh nhất:** `picking_up` F1 tăng **+35.26 pp** (`22.96%` → `58.23%`) và `standing` F1 tăng **+20.07 pp** (`60.96%` → `81.03%`), nhờ lỗi `standing → picking_up` giảm mạnh từ **292** xuống **77** cửa sổ. Tuy nhiên, lỗi `jumping → standing` lại tăng từ 69 lên 128 cửa sổ ở MediaPipe FE, cho thấy chất lượng khớp gốc của MediaPipe hạn chế mức trần cải thiện của FE so với YOLO.

### 2.3. YOLO (No FE) vs MediaPipe (No FE)
- Ngay cả khi **không có Feature Engineering**, YOLO vượt trội MediaPipe trên **tất cả 7 chỉ số**: Macro F1 cao hơn **+8.26 pp** (`75.48%` vs `67.22%`), Overall Accuracy cao hơn **+8.54 pp** (`81.55%` vs `73.01%`), Fall Precision cao hơn **+17.64 pp**, Fall Recall cao hơn **+16.39 pp**, và Fall F1 cao hơn **+17.30 pp** (`77.90%` vs `60.61%`).
- Đồng thời YOLO gọn hơn MediaPipe **-12,288 tham số** (`706,311` vs `718,599`) và huấn luyện nhanh hơn gần gấp đôi (`87.8s` vs `165.2s`).

### 2.4. YOLO (With FE) vs MediaPipe (With FE)
- Khi cùng áp dụng FE, khoảng cách giữa YOLO và MediaPipe càng nới rộng: YOLO FE vượt MediaPipe FE **+13.47 pp** Macro F1 (`89.47%` vs `76.01%`), **+10.20 pp** Overall Accuracy (`90.69%` vs `80.49%`), **+13.30 pp** Fall Precision, **+10.79 pp** Fall Recall, và **+12.20 pp** Fall F1 (`74.20%` vs `62.00%`).
- Nguyên nhân gốc rễ từ chất lượng dữ liệu đầu vào: trên tập Test, tỷ lệ khung hình hợp lệ đồng thời 2 camera (`fused_valid_ratio`) của YOLO đạt **91.49%** (và **87.61%** riêng trên các trial `fall`), trong khi MediaPipe chỉ đạt **70.97%** (và tụt xuống **53.01%** trên các trial `fall` của Subject 16–17). Ngoài ra, không gian đặc trưng 338 chiều của MediaPipe FE nhiều hơn 178 chiều của YOLO FE (`+20,480` tham số ở lớp Spatial Projection), làm tăng nhạy cảm với nhiễu khớp và overfitting trên tập Validation/Test.

---

## 3. Phân tích Chuyên sâu theo Các Trục Kỹ thuật

### 3.1. Hiện tượng Scale Explosion (Trước và Sau FE)
Kết quả Data Audit trên toàn bộ 541 trials mỗi backbone xác nhận mức độ nghiêm trọng của Scale Explosion trên dữ liệu gốc:

| Backbone | Raw min / max (`use_fe=False`) | Raw p99 Trial Max Abs | Số trial có $\|x, y\| > 5$ | Số trial có $\|x, y\| > 100$ | Sau FE (`use_fe=True`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLO** | `-2533.00` / `+1959.02` | `1349.50` | `522 / 541` | `132 / 541` | Kẹp sạch trong `[-5.0, +5.0]` |
| **MediaPipe** | `-4887.63` / `+5835.69` | `1649.90` | `522 / 541` | `203 / 541` | Kẹp sạch trong `[-5.0, +5.0]` |

Khi `use_fe=False`, biên độ ngoại lai lên đến hàng nghìn làm bão hòa tầng `SpatialProjection` (`Linear → LayerNorm → SiLU`), khiến mô hình khó học ranh giới tinh giữa các tư thế đứng/cúi/nhảy. Khi bật `use_fe=True`, `rectify_single_camera` chuẩn hóa lại theo `max(shoulder_dist, torso_len)` và kẹp biên `[-5, 5]`, loại bỏ hoàn toàn các giá trị ngoại lai (0 NaN, 0 Inf).

### 3.2. Hội tụ Huấn luyện, Gradient Norm và Overfitting

| Combo | Epochs chạy | Best Epoch | Mean / Max Grad Norm | Val Loss (Min / Std) | Train–Val Macro F1 Gap tại Best Epoch (pp) | Train–Val Loss Gap tại Best Epoch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO (No FE)** | 26 | 11 | `0.838` / `1.776` | `1.096` / `0.117` | `23.58` | `0.941` |
| **YOLO (With FE)** | 35 | 20 | `0.745` / `1.957` | **`0.812`** / `0.115` | **`16.56`** | **`0.561`** |
| **MediaPipe (No FE)** | 36 | 21 | `0.664` / `1.392` | `1.162` / `0.080` | `27.37` | `0.849` |
| **MediaPipe (With FE)** | 30 | 15 | `0.656` / `1.534` | `1.107` / `0.090` | `24.85` | `0.832` |

- **Hội tụ và ổn định Loss:** `YOLO (With FE)` đạt mức Validation Loss thấp nhất rõ rệt (`0.812` so với `1.096` ở `YOLO No FE` và `1.107–1.162` ở MediaPipe), đồng thời duy trì đường hội tụ tốt nhất tới epoch 20 trước khi dừng sớm ở epoch 35.
- **Gradient Norm:** Nhờ `LayerNorm` trong `SpatialProjection` và Gradient Clipping (`max_norm=1.0`), không có combo nào gặp bùng nổ gradient mất kiểm soát (`mean_grad_norm` nằm trong khoảng `0.656–0.838`, `max_grad_norm` từ `1.392–1.957`). Ở cả hai backbone, phiên bản FE đều có `mean_grad_norm` thấp hơn bản No FE (`0.745` vs `0.838` ở YOLO; `0.656` vs `0.664` ở MediaPipe).
- **Overfitting (khoảng cách Train–Val):** Cả 4 mô hình đều thể hiện mức overfitting nhất định theo Subject (Train Macro F1 đạt `93.9%–97.5%` trong khi Val Macro F1 đạt `70.2%–79.3%`), phản ánh sự khác biệt phong cách vận động giữa 12 chủ thể Train và 3 chủ thể Validation. Tuy nhiên, FE giúp **giảm khoảng cách overfitting rõ rệt** ở cả hai backbone: Train–Val Macro F1 gap giảm từ `23.58 pp` xuống `16.56 pp` (-7.02 pp) ở YOLO và từ `27.37 pp` xuống `24.85 pp` (-2.52 pp) ở MediaPipe.

### 3.3. Nhầm lẫn Giữa Các Cặp Lớp Trọng yếu (Confusion Analysis)

| Combo | `fall → lying` | `lying → fall` | `fall → picking_up` | `picking_up → fall` | `fall → sitting` | `sitting → fall` | `standing → picking_up` | `jumping → standing` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO (No FE)** | 66 (13.69%) | 152 (23.49%) | 5 | 0 | 0 | 0 | 220 | 147 |
| **YOLO (With FE)** | 103 (21.37%) | 147 (22.72%) | **0** | 0 | 0 | 0 | **0** | **0** |
| **MediaPipe (No FE)** | 148 (30.71%) | 255 (39.41%) | 0 | 0 | 0 | 0 | 292 | 69 |
| **MediaPipe (With FE)** | 158 (32.78%) | 227 (35.09%) | 0 | 0 | 2 | 0 | 77 | 128 |

1. **Cặp `fall ↔ lying` (nguồn lỗi chính của cả 4 combo):**
   - Phân tích vị trí tương đối của các cửa sổ `fall → lying` bên trong từng trial ngã của tập Test (`results/evaluation/predictions/*_test_predictions.csv`) cho thấy:
     - Ở **YOLO (With FE)**: **77.67%** số cửa sổ bị dự đoán `fall → lying` (trung bình vị trí tương đối trong trial = `0.653`) nằm ở **nửa sau** của trial ngã — tức giai đoạn đối tượng đã ngã xong và nằm bất động trên đệm, trong khi các cửa sổ dự đoán đúng `fall` tập trung ở nửa đầu/giữa trial (vị trí trung bình = `0.454`).
     - Ở **MediaPipe (With FE)**: **74.68%** số cửa sổ `fall → lying` (vị trí trung bình = `0.633`) cũng rơi vào nửa sau trial ngã (so với `0.430` cho TP `fall`).
   - Do đó, việc `use_fe=True` có Fall Recall mức cửa sổ thấp hơn `use_fe=False` trên tập Test **không chứng tỏ FE phát hiện pha rơi kém hơn**, mà phản ánh sự bất đối xứng giữa việc lọc đỉnh ngã lúc Train (chỉ giữ cửa sổ quanh pha rơi) và việc giữ nguyên nhãn trial-level lúc Test (bao gồm cả đoạn nằm yên sau ngã).
   - Ở chiều ngược lại (`lying → fall`), FE giảm lỗi báo giả trên cả hai backbone (YOLO: `152 → 147`; MediaPipe: `255 → 227`), nhưng tỷ lệ `lying → fall` vẫn còn cao (`22.72%` ở YOLO FE, `35.09%` ở MediaPipe FE), chủ yếu do các khung hình nằm có tư thế/góc nghiêng thân tương tự giai đoạn cuối cú ngã.
2. **Cặp `fall ↔ picking_up`:**
   - Gần như không xảy ra nhầm lẫn trên cả 4 combo; ở YOLO, FE triệt tiêu hoàn toàn 5 lỗi `fall → picking_up` còn sót của bản No FE (`5 → 0`), và không có trường hợp nào `picking_up → fall` trên cả 4 combo.
3. **Cặp `fall ↔ sitting`:**
   - Hoàn toàn không có nhầm lẫn ở YOLO (`0` ở cả hai chiều cho cả No FE và FE) và chỉ có `2` cửa sổ `fall → sitting` ở MediaPipe FE (`0` ở chiều ngược lại). Lớp `sitting` đạt Recall `99.85%–100.00%` trên cả 4 mô hình.

### 3.4. Phân tích Temporal Attention Alignment (Test Fall Trial `sub17_act01_trial02`)
Trial ngã thuộc tập Test được chọn bằng tiêu chí xác định trước từ metadata (không xem trước kết quả dự đoán hay trọng số attention): trial `fall` đầu tiên theo thứ tự alphabet có `fused_valid_ratio >= 0.90` trên cả hai backbone → **`sub17_act01_trial02`** (`fall_using_hands`, Subject 17, 177 frames, YOLO valid ratio `97.74%`, MediaPipe valid ratio `100.00%`).

| Mô hình (FE) | Test Window | Motion Peak (Heuristic) | Attention Peak (Global Frame) | Độ lệch (Frames) | Độ lệch tuyệt đối (Giây @ 18 FPS) | Dự đoán & $P(\text{fall})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO (With FE)** | `[45, 81)` | Frame `63` | Frame `75` (local `30`, $\alpha = 0.036$) | `+12` frames | `0.667 s` | `fall` (`0.973`) |
| **MediaPipe (With FE)** | `[45, 81)` | Frame `62` | Frame `49` (local `4`, $\alpha = 0.338$) | `-13` frames | `0.722 s` | `fall` (`0.646`) |

- **Quan sát trung thực:** Trên trial được chọn không thiên vị này, cả hai mô hình FE đều phân loại đúng cửa sổ là `fall` (YOLO FE tự tin cao hơn rõ rệt: `0.973` vs `0.646`), nhưng **đỉnh trọng số attention không trùng khít tại đúng cùng 1 frame với `find_fall_motion_peak()`**:
  - Với `YOLO (With FE)`, phân bố trọng số attention tương đối trải đều trên cửa sổ ngã (`max α_t = 0.036`, gần ngưỡng đều `1/36 = 0.028`) và đạt cực đại ở frame `75` (sau motion peak 12 frames = `0.667s`, vùng kết thúc va chạm/tiếp đất). Vì BiLSTM tích hợp ngữ cảnh hai chiều vào mỗi trạng thái ẩn $h_t$, trạng thái ở các frame cuối cửa sổ đã tổng hợp thông tin của cả cú ngã.
  - Với `MediaPipe (With FE)`, attention tập trung sắc hơn (`max α_t = 0.338`) tại frame `49` (trước motion peak 13 frames = `0.722s`, pha bắt đầu mất thăng bằng).
- **Cảnh báo diễn giải:** `find_fall_motion_peak()` chỉ là một **heuristic** dựa trên vận tốc trung bình các khớp đã làm mượt, **không phải nhãn thời điểm va chạm ground-truth**. Tương tự, biểu đồ Temporal Attention (`results/evaluation/figures/attention_fall_peak.png`) chỉ đóng vai trò **bằng chứng mô tả (descriptive evidence)**, không chứng minh quan hệ nhân quả giữa vị trí đỉnh attention và quyết định phân loại.

### 3.5. Tham số Mô hình và Thời gian Huấn luyện
- **Số tham số:** Kiến trúc BiLSTM và Classification Head hoàn toàn giữ nguyên; sự chênh lệch số tham số hoàn toàn đến từ tầng `SpatialProjection` (`Linear(input_dim, 128)`):
  - `YOLO (No FE)` (`102`): `706,311` tham số
  - `YOLO (With FE)` (`178`): `716,039` tham số (`+9,728`, +1.38%)
  - `MediaPipe (No FE)` (`198`): `718,599` tham số
  - `MediaPipe (With FE)` (`338`): `736,519` tham số (`+17,920`, +2.49%)
- **Thời gian huấn luyện (RTX 4050 Laptop GPU):** Tất cả 4 mô hình hoàn thành nhanh trong khoảng `87.8s – 165.2s` (`2.97s – 4.59s/epoch`). Đáng chú ý, `YOLO (With FE)` có tốc độ mỗi epoch nhanh nhất (`2.97s/epoch` so với `3.37s/epoch` của `YOLO No FE`) nhờ số cửa sổ huấn luyện ít hơn sau khi lọc các đoạn nằm tĩnh của lớp `fall` (`12,757` vs `15,158` windows).

---

## 4. Kết luận Dựa trên Số liệu Thực tế

1. **Tổ hợp tốt nhất tổng thể cho bài toán HAR 7 lớp là `YOLO (With FE)` (Combo 2):** Đạt `90.69%` Overall Accuracy và `89.47%` Macro F1 trên tập Test unseen subjects (cao hơn combo đứng thứ hai tới **+13.47 pp** Macro F1), với chi phí tham số chỉ tăng `+1.38%` so với YOLO No FE và thời gian mỗi epoch nhanh nhất (`2.97s`).
2. **Không mặc định FE thắng trên mọi chỉ số đơn lẻ:** FE cải thiện rất mạnh khả năng phân biệt các hành động có vận tốc và tư thế dễ nhầm (`picking_up`, `standing`, `jumping`), nâng Macro F1 lên `+13.99 pp` (YOLO) và `+8.79 pp` (MediaPipe). Tuy nhiên, trên tập Test đánh giá theo nhãn trial-level chưa lọc, `YOLO (No FE)` đạt **Fall Recall (`84.85%`) và Fall F1 (`77.90%`) cao hơn** `YOLO (With FE)` (`76.97%` và `74.20%`) vì `No FE` vẫn giữ các đoạn nằm yên sau ngã trong tập Train của lớp `fall`.
3. **YOLO vượt trội MediaPipe nhất quán ở cả hai chế độ:** Dưới cùng điều kiện thực nghiệm, YOLO vượt MediaPipe từ `+8.26 pp` đến `+13.47 pp` Macro F1 và `+12.20 pp` đến `+17.30 pp` Fall F1, phù hợp trực tiếp với độ phủ tracking 2 camera cao hơn đáng kể trên tập Test (`91.49%` vs `70.97%` tổng thể; `87.61%` vs `53.01%` trên các trial ngã).

---

## 5. Các Hạn chế Phương pháp luận (Limitations)

Kết quả trên cần được diễn giải cẩn trọng trong bối cảnh 6 hạn chế sau của thiết kế thực nghiệm hiện tại:

1. **Feature Engineering là một can thiệp gộp (Bundled Preprocessing Intervention):** Cờ `use_fe=True` đồng thời thay đổi **hai yếu tố**: (a) biến đổi đặc trưng (khử Scale Explosion + vận tốc + 8 đặc trưng hình học) và (b) lọc cửa sổ huấn luyện lớp `fall` bằng `find_fall_motion_peak()` (`4,286 → 1,885` cửa sổ ở YOLO). Thiết kế 4 combo hiện tại không tách rời tác động riêng lẻ của từng thành phần.
2. **Thay đổi số tham số tại Spatial Projection:** Do chiều đặc trưng đầu vào khác nhau (`102`, `178`, `198`, `338`), tầng tuyến tính đầu tiên `nn.Linear(input_dim, 128)` có dung lượng tham số chênh lệch nhẹ giữa 4 mô hình (`706k – 736k`, tối đa `+4.28%`).
3. **Nhiễu nhãn mức trial (Trial-level Label Noise) trên Validation và Test:** Toàn bộ cửa sổ trong một trial `fall` của Validation/Test — bao gồm cả nhiều giây đối tượng nằm bất động trên đệm sau khi ngã — đều bị gán nhãn `fall`. Điều này làm giảm một cách giả tạo Fall Recall mức cửa sổ của các mô hình FE và làm tăng mơ hồ giữa hai lớp `fall` và `lying`.
4. **Cửa sổ trượt có độ chồng lấn lớn (Overlapping Sliding Windows):** Với `WINDOW_SIZE = 36` và `EVAL_STRIDE = 9`, các cửa sổ liên tiếp trên tập Validation/Test chồng lấn 75% số frame (27/36 frames), do đó các mẫu đánh giá không độc lập thống kê (non-i.i.d.) và các khoảng tin cậy chuẩn theo mẫu độc lập không áp dụng trực tiếp.
5. **Quy mô chủ thể kiểm thử nhỏ (Only Two Unseen Subjects):** Tập Test chỉ gồm **2 chủ thể** (`Subject 16` và `Subject 17`, 66 trials), nên phương sai theo từng cá nhân (inter-subject variance) có thể ảnh hưởng đáng kể đến điểm số tuyệt đối.
6. **Chỉ số mức cửa sổ không tương đương hiệu năng mức sự kiện hay Real-time:** Accuracy, Macro F1 và Fall Recall ở đây được tính trên từng cửa sổ 2 giây độc lập với `argmax`. Hiệu năng hệ thống cảnh báo ngã thực tế (event-level detection rate, độ trễ cảnh báo, số báo giả mỗi giờ với hậu xử lý EMA/threshold/cooldown) cần được đánh giá riêng theo chuẩn event-level trong môi trường triển khai.
