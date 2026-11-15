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

        # 2. Bộ nhớ đệm RAM lưu sẵn đặc trưng của các trials (chỉ tốn ~120MB RAM, tăng tốc Epoch gấp ~50 lần)
        self.trial_cache: Dict[str, np.ndarray] = {}

        # 3. Xây dựng danh sách cửa sổ (Index Windows) & nạp cache
        self.samples = self._prepare_windows()

    def _prepare_windows(self) -> List[Dict[str, Any]]:
        """
        Quét qua toàn bộ trials của split, tiền tính toán đặc trưng vào RAM cache
        và lập danh sách các cửa sổ trượt.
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

            # Nạp .npy và trích xuất đặc trưng 1 lần duy nhất cho mỗi trial -> lưu vào RAM cache
            full_npy_path = self.base_dir / npy_rel_path
            raw_kp = np.load(full_npy_path)
            trial_feats = extract_features(
                raw_kp,
                model_type=self.model_type,
                use_fe=self.use_fe,
            )  # (T_trial, F_in)
            self.trial_cache[npy_rel_path] = trial_feats
            n_frames = trial_feats.shape[0]

            # Lấy motion peak nếu là trial ngã ở tập train (khi bật use_fe=True)
            is_fall_trial = (class_idx == FALL_CLASS_IDX)
            fall_peak = None
            if is_fall_trial and self.split == 'train' and self.use_fe:
                try:
                    fall_peak = find_fall_motion_peak(trial_feats, model_type=self.model_type)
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

    def _apply_feature_augmentation(self, feats: np.ndarray) -> np.ndarray:
        """
        Thực hiện Single-Camera Dropout và Gaussian Jittering trực tiếp trên
        tensor đặc trưng đã cache trong RAM (cực nhanh, không cần chạy lại extract_features).
        """
        feats = feats.copy()
        T_win = feats.shape[0]
        n_kp_per_cam = 17 if self.model_type == 'yolo' else 33
        V = n_kp_per_cam * 2

        if self.use_fe:
            # Cấu trúc feats khi use_fe=True:
            # - [0 : V*5]: khớp (Cam1: [0 : n_kp*5], Cam2: [n_kp*5 : V*5]), mỗi khớp [x, y, dx, dy, conf]
            # - [V*5 : V*5+4]: Cam1 body features
            # - [V*5+4 : V*5+8]: Cam2 body features
            c1_joint_end = n_kp_per_cam * 5
            c2_joint_end = V * 5

            # A. Single-Camera Dropout
            if np.random.rand() < self.camera_dropout_p:
                if np.random.rand() < 0.5:
                    feats[:, :c1_joint_end] = 0.0
                    feats[:, c2_joint_end : c2_joint_end + 4] = 0.0
                else:
                    feats[:, c1_joint_end:c2_joint_end] = 0.0
                    feats[:, c2_joint_end + 4 : c2_joint_end + 8] = 0.0

            # B. Gaussian Noise nhẹ trên các khớp hợp lệ
            if np.random.rand() < 0.3:
                joint_view = feats[:, :c2_joint_end].reshape(T_win, V, 5)
                has_kp = joint_view[:, :, 4] > 0.15
                noise = np.random.normal(0.0, 0.015, size=(T_win, V, 2)).astype(np.float32)
                joint_view[:, :, :2][has_kp] += noise[has_kp]
        else:
            # Cấu trúc feats khi use_fe=False: [0 : V*3], mỗi khớp [x, y, conf]
            c1_end = n_kp_per_cam * 3
            c2_end = V * 3

            if np.random.rand() < self.camera_dropout_p:
                if np.random.rand() < 0.5:
                    feats[:, :c1_end] = 0.0
                else:
                    feats[:, c1_end:c2_end] = 0.0

            if np.random.rand() < 0.3:
                joint_view = feats.reshape(T_win, V, 3)
                has_kp = joint_view[:, :, 2] > 0.15
                noise = np.random.normal(0.0, 0.015, size=(T_win, V, 2)).astype(np.float32)
                joint_view[:, :, :2][has_kp] += noise[has_kp]

        return feats

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample_info = self.samples[idx]
        npy_rel_path = sample_info['npy_rel_path']

        # Lấy trực tiếp từ RAM cache (0.01ms, không đọc đĩa)
        trial_feats = self.trial_cache[npy_rel_path]  # (T_trial, F_in)

        start = sample_info['start_frame']
        end = sample_info['end_frame']
        feats = trial_feats[start:end].copy()  # (T_clip, F_in)

        # 1. Padding nếu chuỗi ngắn hơn window_size
        pad_needed = sample_info['pad_needed']
        valid_mask = np.ones(self.window_size, dtype=bool)

        if pad_needed > 0:
            F_in = feats.shape[1]
            pad_arr = np.zeros((pad_needed, F_in), dtype=np.float32)
            feats = np.concatenate([feats, pad_arr], axis=0)
            valid_mask[end:] = False

        # 2. Augmentation trên tập Train (trực tiếp trên tensor đặc trưng đã cache)
        if self.augment:
            feats = self._apply_feature_augmentation(feats)

        # Trả về tensor PyTorch
        feats_tensor = torch.from_numpy(feats).float()
        label_tensor = torch.tensor(sample_info['class_idx'], dtype=torch.long)
        mask_tensor = torch.from_numpy(valid_mask).bool()

        return feats_tensor, label_tensor, mask_tensor

