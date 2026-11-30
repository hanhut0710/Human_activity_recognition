"""
models/BiLSTM/bilstm.py

Kiến trúc mạng BiLSTM với Spatial Projection & Temporal Attention Pooling
cho bài toán Human Activity Recognition và Phát hiện té ngã (Fall Detection).

Bao gồm:
- SpatialProjection: Chiếu không gian đặc trưng về chiều ẩn
- TemporalAttention: Cơ chế Attention theo thời gian có hỗ trợ Masking
- HARBiLSTM: Mô hình BiLSTM hoàn chỉnh
- Các hàm tiện ích: save_model, load_model dùng chung cho Training và Demo
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

try:
    from config.Config import (
        RAW_FEATURE_DIMS,
        FEATURE_DIMS,
        NUM_CLASSES,
        BILSTM_CONFIG,
        CHECKPOINT_BILSTM_DIR,
        CLASSES,
    )
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from config.Config import (
        RAW_FEATURE_DIMS,
        FEATURE_DIMS,
        NUM_CLASSES,
        BILSTM_CONFIG,
        CHECKPOINT_BILSTM_DIR,
        CLASSES,
    )


class TemporalAttention(nn.Module):
    """
    Cơ chế Temporal Attention tính trọng số cho từng frame trong cửa sổ:
    alpha_t = softmax(w^T * tanh(W * h_t + b))
    Hỗ trợ valid_mask để bỏ qua các frame không có người / frame padding.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1, bias=False),
        )

    def forward(
        self,
        lstm_out: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            lstm_out: (B, T, hidden_dim)
            mask: (B, T) bool, True là frame hợp lệ, False là rỗng/padding
        Returns:
            context: (B, hidden_dim) vector đại diện cửa sổ
            weights: (B, T) trọng số attention của từng frame
        """
        scores = self.proj(lstm_out).squeeze(-1)  # (B, T)

        if mask is not None:
            # Gán -inf cho frame không hợp lệ để softmax đưa về 0
            scores = scores.masked_fill(~mask, -1e9)

        weights = F.softmax(scores, dim=-1)        # (B, T)

        # Tránh trường hợp cả sequence bị mask -> weights thành NaN
        weights = torch.nan_to_num(weights, nan=0.0)

        # Context vector: (B, 1, T) x (B, T, hidden_dim) -> (B, hidden_dim)
        context = torch.bmm(weights.unsqueeze(1), lstm_out).squeeze(1)
        return context, weights


class HARBiLSTM(nn.Module):
    """
    Mô hình BiLSTM kết hợp Temporal Attention:
    Input: (Batch, Window_Size, Feature_Dim)
    1. Spatial Projection: Linear -> LayerNorm -> SiLU -> Dropout
    2. 2-Layer BiLSTM
    3. Temporal Attention Pooling
    4. Classification Head: Linear -> ReLU -> Dropout -> Linear -> 7 Classes
    """
    def __init__(
        self,
        input_dim: int = FEATURE_DIMS['yolo'],
        hidden_dim: int = BILSTM_CONFIG['hidden_dim'],
        num_layers: int = BILSTM_CONFIG['num_layers'],
        num_classes: int = NUM_CLASSES,
        dropout: float = BILSTM_CONFIG['dropout'],
        use_attention: bool = BILSTM_CONFIG['use_attention'],
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.use_attention = use_attention

        # 1. Spatial Encoder
        self.spatial_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # 2. BiLSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_out_dim = hidden_dim * 2  # Bidirectional

        # 3. Temporal Pooling (Attention hoặc Mean+Max pooling)
        if use_attention:
            self.attention = TemporalAttention(hidden_dim=lstm_out_dim)
        else:
            self.attention = None

        # 4. Classifier
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: (B, T, input_dim) tensor đặc trưng chuỗi
            mask: (B, T) bool tensor hợp lệ (tùy chọn)
        Returns:
            logits: (B, num_classes)
            attn_weights: (B, T) nếu có attention, ngược lại None
        """
        # 1. Spatial Projection
        proj = self.spatial_proj(x)  # (B, T, hidden_dim)

        # 2. BiLSTM
        lstm_out, _ = self.lstm(proj)  # (B, T, hidden_dim * 2)

        # 3. Temporal Pooling
        if self.use_attention:
            context, attn_weights = self.attention(lstm_out, mask=mask)
        else:
            if mask is not None:
                mask_expanded = mask.unsqueeze(-1).float()
                sum_out = (lstm_out * mask_expanded).sum(dim=1)
                lens = mask_expanded.sum(dim=1).clamp(min=1.0)
                context = sum_out / lens
            else:
                context = lstm_out.mean(dim=1)
            attn_weights = None

        # 4. Classification Head
        logits = self.classifier(context)  # (B, num_classes)
        return logits, attn_weights


def build_model(model_type: str = 'yolo', use_fe: bool = True, **kwargs) -> HARBiLSTM:
    """
    Hàm khởi tạo nhanh mô hình dựa trên pose backbone và chế độ Feature Engineering:
    - Khi use_fe=True (Có Feature Engineering):
        + 'yolo': input_dim = 178
        + 'mediapipe': input_dim = 338
    - Khi use_fe=False (Không có Feature Engineering - Raw Baseline):
        + 'yolo': input_dim = 102
        + 'mediapipe': input_dim = 198
    """
    dim_map = FEATURE_DIMS if use_fe else RAW_FEATURE_DIMS
    input_dim = dim_map.get(model_type, dim_map['yolo'])
    return HARBiLSTM(input_dim=input_dim, **kwargs)


def save_checkpoint(
    model: HARBiLSTM,
    path: Path,
    model_type: str = 'yolo',
    use_fe: bool = True,
    window_size: int = 36,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Lưu checkpoint theo cấu trúc chuẩn bàn giao cho Team Demo:
    Chứa cả state_dict và metadata cấu hình để tự động load mà không lo lệch chiều.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        'model_state_dict': model.state_dict(),
        'model_type': model_type,
        'use_fe': use_fe,
        'input_dim': model.input_dim,
        'hidden_dim': model.hidden_dim,
        'num_layers': model.num_layers,
        'num_classes': model.num_classes,
        'use_attention': model.use_attention,
        'window_size': window_size,
        'classes': CLASSES,
    }
    if extra_meta:
        state.update(extra_meta)

    torch.save(state, path)
    return path


def _torch_load_compat(path: Path, device: str = 'cpu') -> Dict[str, Any]:
    """Load checkpoint dict safely across PyTorch 2.2 and 2.6+."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_checkpoint(
    path: Path,
    device: str = 'cpu',
) -> Tuple[HARBiLSTM, Dict[str, Any]]:
    """
    Nạp model từ file .pt đã lưu:
    Tự động đọc cấu hình trong checkpoint và trả về mô hình sẵn sàng ở chế độ eval().
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {path}")

    checkpoint = _torch_load_compat(path, device=device)

    model = HARBiLSTM(
        input_dim=checkpoint['input_dim'],
        hidden_dim=checkpoint.get('hidden_dim', BILSTM_CONFIG['hidden_dim']),
        num_layers=checkpoint.get('num_layers', BILSTM_CONFIG['num_layers']),
        num_classes=checkpoint.get('num_classes', NUM_CLASSES),
        use_attention=checkpoint.get('use_attention', True),
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    return model, checkpoint

