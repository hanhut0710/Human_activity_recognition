"""
app/api/schemas/stream_schema.py

Pydantic request/response schemas for real-time stream endpoints.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from config.Config import DEMO_CONFIG


class StartStreamRequest(BaseModel):
    model_config = {"extra": "forbid"}

    source_type: Literal["webcam", "file", "upfall_trial"] = "upfall_trial"
    model_type: Literal["yolo", "mediapipe"] = "yolo"
    use_fe: bool = True
    checkpoint_name: Optional[str] = None
    webcam_id: int = Field(default=0, ge=0)
    video_path: Optional[str] = None
    trial_key: Optional[str] = None
    split: Literal["train", "valid", "test"] = "test"
    fall_threshold: float = Field(default=float(DEMO_CONFIG["fall_threshold"]), ge=0.05, le=0.99)
    fall_confirm_count: int = Field(default=int(DEMO_CONFIG.get("fall_confirm_count", 2)), ge=1, le=10)
    latch_fall_alert: bool = Field(default=bool(DEMO_CONFIG.get("latch_fall_alert", True)))
    infer_stride: int = Field(default=int(DEMO_CONFIG["infer_stride"]), ge=1, le=18)
    ema_alpha: float = Field(default=float(DEMO_CONFIG["ema_alpha"]), ge=0.05, le=1.0)
    alert_hold_sec: float = Field(default=float(DEMO_CONFIG["alert_hold_sec"]), ge=0.5, le=15.0)
    target_fps: float = Field(default=22.0, ge=0.0, le=120.0)
    loop: bool = True
    live_pose_on_trial: bool = False
    yolo_weights: str = "yolo11m-pose.pt"
    mp_variant: Literal["lite", "full", "heavy"] = "full"
    rot_tta: bool = False
