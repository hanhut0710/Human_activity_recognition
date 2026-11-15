"""
preprocessing/har_dataset.py

Dataset PyTorch cho bài toán Human Activity Recognition (HAR) trên UP-Fall dataset.
Đọc trực tiếp từ keypoints/{model_type}/ và metadata_all.csv.

Các tính năng chính:
- Nạp chuỗi keypoints .npy và chạy Feature Engineering chuẩn
- Lọc cửa sổ tĩnh trong trial 'fall' để chống nhiễu nhãn (intra-trial noise)
- Cắt sliding window theo stride thích ứng (Class-adaptive Stride)
- Data Augmentation (Camera Dropout, Gaussian Noise, Frame Dropout) phục vụ demo
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

try:
    from config.Config import (
        KEYPOINTS_DIR,
        WINDOW_SIZE,
        EVAL_STRIDE,
        TRAIN_STRIDE_BY_CLASS,
        CLASS_TO_IDX,
        FALL_CLASS_IDX,
        TRAIN_CONFIG,
    )
    from preprocessing.feature_engineering import extract_features, find_fall_motion_peak
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config.Config import (
        KEYPOINTS_DIR,
        WINDOW_SIZE,
        EVAL_STRIDE,
        TRAIN_STRIDE_BY_CLASS,
        CLASS_TO_IDX,
        FALL_CLASS_IDX,
        TRAIN_CONFIG,
    )
    from preprocessing.feature_engineering import extract_features, find_fall_motion_peak


class HARDataset(Dataset):
    """
    PyTorch Dataset nạp keypoints theo cửa sổ trượt (Sliding Window).
    Hỗ trợ cả 2 chế độ thực nghiệm:
    - use_fe=True: Có Feature Engineering (178 chiều cho YOLO, 338 chiều cho MediaPipe) + lọc đỉnh ngã
    - use_fe=False: Không có Feature Engineering (102 chiều cho YOLO, 198 chiều cho MediaPipe)
    """
    def __init__(
        self,
        split: str = 'train',
        model_type: str = 'yolo',
        use_fe: bool = True,
        window_size: int = WINDOW_SIZE,
        keypoints_dir: Optional[Path] = None,
        augment: bool = False,
        camera_dropout_p: float = TRAIN_CONFIG['camera_dropout_p'],
    ):
        super().__init__()
        self.split = split
        self.model_type = model_type
        self.use_fe = use_fe
        self.window_size = window_size
        self.augment = augment and (split == 'train')
        self.camera_dropout_p = camera_dropout_p
        self.base_dir = Path(keypoints_dir) if keypoints_dir else KEYPOINTS_DIR

        # 1. Đọc metadata tổng
        meta_csv = self.base_dir / model_type / "metadata_all.csv"
        if not meta_csv.exists():
            raise FileNotFoundError(f"Missing metadata CSV at {meta_csv}")

        df = pd.read_csv(meta_csv)
        self.df_split = df[df['split'] == split].reset_index(drop=True)

        # 2. Xây dựng danh sách cửa sổ (Index Windows)
        self.samples = self._prepare_windows()

    def _prepare_windows(self) -> List[Dict[str, Any]]:
        """
        Quét qua toàn bộ trials của split và lập danh sách các cửa sổ trượt.
        """
        samples = []

        for _, row in self.df_split.iterrows():
            trial_key = row['trial_key']
            class_name = row['class_name']
            class_idx = row['class_idx']
            n_frames = int(row['n_frames'])
            npy_rel_path = row['npy_rel_path']

            # Chọn bước trượt (stride)
            if self.split == 'train':
                stride = TRAIN_STRIDE_BY_CLASS.get(class_name, 9)
            else:
                stride = EVAL_STRIDE

            # Đọc npy tạm thời để lấy motion peak nếu là trial ngã ở tập train (khi bật use_fe=True)
            is_fall_trial = (class_idx == FALL_CLASS_IDX)
            fall_peak = None
            if is_fall_trial and self.split == 'train' and self.use_fe:
                try:
                    full_npy_path = self.base_dir / npy_rel_path
                    raw_kp = np.load(full_npy_path)
                    # Trích xuất đặc trưng sạch scale rồi tìm đỉnh ngã bằng find_fall_motion_peak
                    feats = extract_features(raw_kp, model_type=self.model_type, use_fe=True)
                    fall_peak = find_fall_motion_peak(feats, model_type=self.model_type)
                except Exception:
                    fall_peak = n_frames // 2

            # Cắt cửa sổ trượt [start, start + window_size]
            if n_frames < self.window_size:
                # Nếu chuỗi ngắn hơn window_size -> lấy 1 cửa sổ và padding sau
                samples.append({
                    'npy_rel_path': npy_rel_path,
                    'start_frame': 0,
                    'end_frame': n_frames,
                    'class_idx': class_idx,
                    'class_name': class_name,
                    'pad_needed': self.window_size - n_frames,
                })
            else:
                for start in range(0, n_frames - self.window_size + 1, stride):
                    end = start + self.window_size

                    # Lọc cửa sổ tĩnh trong trial fall ở tập Train (khi use_fe=True):
                    # Cửa sổ phải chứa hoặc nằm sát vùng đỉnh ngã [fall_peak - 25, fall_peak + 20]
                    # để không gán nhãn nhầm các đoạn nằm bất động ở cuối trial
                    if is_fall_trial and self.split == 'train' and self.use_fe and fall_peak is not None:
                        fall_window_range = (fall_peak - 25, fall_peak + 20)
                        # Kiểm tra xem cửa sổ có giao thoa với vùng ngã không
                        if end < fall_window_range[0] or start > fall_window_range[1]:
                            continue

                    samples.append({
                        'npy_rel_path': npy_rel_path,
                        'start_frame': start,
                        'end_frame': end,
                        'class_idx': class_idx,
                        'class_name': class_name,
                        'pad_needed': 0,
                    })

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample_info = self.samples[idx]
        npy_path = self.base_dir / sample_info['npy_rel_path']

        raw_kps = np.load(npy_path)  # (T_trial, V, 3)

        start = sample_info['start_frame']
        end = sample_info['end_frame']
        window_raw = raw_kps[start:end].copy()  # (T_clip, V, 3)

        # 1. Padding nếu chuỗi ngắn hơn window_size
        pad_needed = sample_info['pad_needed']
        valid_mask = np.ones(self.window_size, dtype=bool)

        if pad_needed > 0:
            V, C = window_raw.shape[1], window_raw.shape[2]
            pad_arr = np.zeros((pad_needed, V, C), dtype=np.float32)
            window_raw = np.concatenate([window_raw, pad_arr], axis=0)
            valid_mask[end:] = False

        # 2. Augmentation trên tập Train (chỉ bật khi augment=True)
        if self.augment:
            n_kp_per_cam = 17 if self.model_type == 'yolo' else 33

            # A. Single-Camera Dropout (Chịu lỗi demo 1 webcam)
            if np.random.rand() < self.camera_dropout_p:
                if np.random.rand() < 0.5:
                    window_raw[:, :n_kp_per_cam, :] = 0.0   # Mất Cam 1
                else:
                    window_raw[:, n_kp_per_cam:, :] = 0.0   # Mất Cam 2

            # B. Gaussian Noise nhẹ trên các khớp hợp lệ
            if np.random.rand() < 0.3:
                noise = np.random.normal(0, 0.015, size=window_raw[:, :, :2].shape).astype(np.float32)
                has_kp = window_raw[:, :, 2] > 0.15
                window_raw[:, :, :2][has_kp] += noise[has_kp]

        # 3. Trích xuất đặc trưng (use_fe=True -> 178/338 chiều; use_fe=False -> 102/198 chiều)
        feats = extract_features(
            window_raw,
            model_type=self.model_type,
            use_fe=self.use_fe,
        )  # (window_size, F_in)

        # Trả về tensor PyTorch
        feats_tensor = torch.from_numpy(feats).float()
        label_tensor = torch.tensor(sample_info['class_idx'], dtype=torch.long)
        mask_tensor = torch.from_numpy(valid_mask).bool()

        return feats_tensor, label_tensor, mask_tensor

