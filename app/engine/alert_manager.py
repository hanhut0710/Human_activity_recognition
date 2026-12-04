"""
app/engine/alert_manager.py

Manages EMA probability smoothing, consecutive-hit fall confirmation,
latching fall alerts (staying active until end of video or manual reset),
and structured fall event logs.
"""

from __future__ import annotations

from datetime import datetime
import time
from typing import Any, Dict, List, Optional

import numpy as np

from config.Config import CLASSES, DEMO_CONFIG, FALL_CLASS_IDX


class FallAlertManager:
    """Stateful alert processor separated from video capture and BiLSTM inference."""

    def __init__(
        self,
        fall_threshold: float = float(DEMO_CONFIG["fall_threshold"]),
        fall_confirm_count: int = int(DEMO_CONFIG.get("fall_confirm_count", 2)),
        latch_fall_alert: bool = bool(DEMO_CONFIG.get("latch_fall_alert", True)),
        ema_alpha: float = float(DEMO_CONFIG["ema_alpha"]),
        alert_hold_sec: float = float(DEMO_CONFIG["alert_hold_sec"]),
    ) -> None:
        self.fall_threshold = float(fall_threshold)
        self.fall_confirm_count = max(1, int(fall_confirm_count))
        self.latch_fall_alert = bool(latch_fall_alert)
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.alert_hold_sec = float(alert_hold_sec)

        self.ema_probs = np.zeros(len(CLASSES), dtype=np.float32)
        self.raw_probs = np.zeros(len(CLASSES), dtype=np.float32)

        self._last_fall_alert_ts = 0.0
        self._last_fall_log_ts = 0.0
        self._consecutive_hits = 0
        self.fall_latched = False
        self.fall_latch_frame: Optional[int] = None
        self.fall_latch_prob = 0.0
        self.fall_latch_time: Optional[str] = None
        self.fall_logs: List[Dict[str, Any]] = []

    def configure(
        self,
        fall_threshold: float,
        fall_confirm_count: int,
        latch_fall_alert: bool,
        ema_alpha: float,
        alert_hold_sec: float,
    ) -> None:
        self.fall_threshold = float(fall_threshold)
        self.fall_confirm_count = max(1, int(fall_confirm_count))
        self.latch_fall_alert = bool(latch_fall_alert)
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.alert_hold_sec = float(alert_hold_sec)
        self.reset_predictions_and_alert()

    def reset_alert_only(self) -> None:
        """Clear latched alert and consecutive hit counter without wiping probabilities."""
        self._last_fall_alert_ts = 0.0
        self._last_fall_log_ts = 0.0
        self._consecutive_hits = 0
        self.fall_latched = False
        self.fall_latch_frame = None
        self.fall_latch_prob = 0.0
        self.fall_latch_time = None

    def reset_predictions_and_alert(self) -> None:
        self.ema_probs.fill(0.0)
        self.raw_probs.fill(0.0)
        self.reset_alert_only()

    def clear_logs(self) -> None:
        self.fall_logs.clear()

    def update(
        self,
        raw_probs: Optional[np.ndarray],
        frame_idx: int,
        source_label: str,
        model_tag: str,
    ) -> Dict[str, Any]:
        """
        Update EMA probabilities (when raw_probs is not None) and evaluate fall alert rules.
        """
        ran_inference = raw_probs is not None
        if ran_inference:
            probs = np.asarray(raw_probs, dtype=np.float32)
            if float(self.ema_probs.sum()) <= 1e-6:
                self.ema_probs = probs.copy()
            else:
                self.ema_probs = (self.ema_alpha * probs + (1.0 - self.ema_alpha) * self.ema_probs).astype(np.float32)
            self.raw_probs = probs.copy()

        now = time.time()
        probs_sum = float(self.ema_probs.sum())

        if probs_sum > 1e-6:
            norm_probs = self.ema_probs / probs_sum
            fall_prob = float(norm_probs[FALL_CLASS_IDX])
            best_idx = int(np.argmax(norm_probs))
            pred_cls = CLASSES[best_idx]
            pred_prob = float(norm_probs[best_idx])

            if ran_inference:
                if fall_prob >= self.fall_threshold:
                    self._consecutive_hits += 1
                else:
                    self._consecutive_hits = 0

                if self._consecutive_hits >= self.fall_confirm_count:
                    self._handle_confirmed_fall(now, frame_idx, fall_prob, source_label, model_tag)
        else:
            fall_prob = 0.0
            pred_cls = "warming_up"
            pred_prob = 0.0

        return {
            "predicted_class": pred_cls,
            "predicted_prob": pred_prob,
            "fall_prob": fall_prob,
            "is_fall_alert": self.is_alert_active(now),
            "fall_latched": bool(self.fall_latched),
            "fall_latch_frame": self.fall_latch_frame,
            "fall_latch_prob": float(self.fall_latch_prob),
            "fall_latch_time": self.fall_latch_time,
        }

    def _handle_confirmed_fall(
        self,
        now: float,
        frame_idx: int,
        fall_prob: float,
        source_label: str,
        model_tag: str,
    ) -> None:
        if self.latch_fall_alert:
            if not self.fall_latched:
                self.fall_latched = True
                self.fall_latch_frame = int(frame_idx)
                self.fall_latch_prob = float(fall_prob)
                self.fall_latch_time = datetime.now().strftime("%H:%M:%S")
                self._last_fall_alert_ts = now
                self._last_fall_log_ts = now
                self._append_log(
                    timestamp=self.fall_latch_time,
                    source_label=source_label,
                    frame_idx=frame_idx,
                    fall_prob=fall_prob,
                    model_tag=model_tag,
                    status="FALL DETECTED (LATCHED)",
                )
            else:
                self.fall_latch_prob = max(self.fall_latch_prob, float(fall_prob))
                self._last_fall_alert_ts = now
        else:
            if (now - self._last_fall_alert_ts) > self.alert_hold_sec:
                self._last_fall_log_ts = 0.0
            self._last_fall_alert_ts = now
            if (now - self._last_fall_log_ts) >= self.alert_hold_sec:
                self._last_fall_log_ts = now
                self._append_log(
                    timestamp=datetime.now().strftime("%H:%M:%S"),
                    source_label=source_label,
                    frame_idx=frame_idx,
                    fall_prob=fall_prob,
                    model_tag=model_tag,
                    status="FALL DETECTED",
                )

    def _append_log(
        self,
        timestamp: str,
        source_label: str,
        frame_idx: int,
        fall_prob: float,
        model_tag: str,
        status: str,
    ) -> None:
        self.fall_logs.insert(
            0,
            {
                "timestamp": timestamp,
                "source": source_label,
                "frame_idx": int(frame_idx),
                "fall_prob": round(fall_prob * 100.0, 1),
                "model": model_tag,
                "status": status,
            },
        )
        if len(self.fall_logs) > 100:
            self.fall_logs = self.fall_logs[:100]

    def is_alert_active(self, now: Optional[float] = None) -> bool:
        if self.latch_fall_alert:
            return bool(self.fall_latched)
        cur = time.time() if now is None else now
        return (cur - self._last_fall_alert_ts) <= self.alert_hold_sec

    def get_probabilities_snapshot(self) -> Dict[str, Any]:
        probs = self.ema_probs.copy()
        total_p = float(probs.sum())
        if total_p <= 1e-6:
            probs_dict = {cls_name: 0.0 for cls_name in CLASSES}
            return {
                "probs": probs_dict,
                "probs_list": [0.0] * len(CLASSES),
                "predicted_class": "waiting_buffer",
                "predicted_prob": 0.0,
                "fall_prob": 0.0,
            }
        probs_norm = probs / total_p
        probs_dict = {cls_name: round(float(probs_norm[i]), 4) for i, cls_name in enumerate(CLASSES)}
        best_idx = int(np.argmax(probs_norm))
        return {
            "probs": probs_dict,
            "probs_list": [probs_dict[c] for c in CLASSES],
            "predicted_class": CLASSES[best_idx],
            "predicted_prob": round(float(probs_norm[best_idx]), 4),
            "fall_prob": round(float(probs_norm[FALL_CLASS_IDX]), 4),
        }
