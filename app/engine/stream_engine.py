"""
app/engine/stream_engine.py

High-performance background inference orchestrator:
- Reuses cached models from ModelRegistry (< 50ms Start/switch latency)
- Lock-free feature extraction & BiLSTM inference (zero lock contention for /telemetry)
- Condition-based MJPEG frame broadcaster (only pushes bytes when a new frame is ready)
"""

from __future__ import annotations

import collections
from dataclasses import asdict, dataclass
import threading
import time
from typing import Any, Deque, Dict, Iterator, Optional

import numpy as np
import torch

from config.Config import DEMO_CONFIG, FEATURE_DIMS, RAW_FEATURE_DIMS, WINDOW_SIZE
from models.BiLSTM.bilstm import HARBiLSTM
from preprocessing.feature_engineering import extract_features
from app.engine.alert_manager import FallAlertManager
from app.engine.model_registry import ModelRegistry
from app.engine.renderer import draw_hud_overlay, encode_jpeg, make_standby_jpeg
from app.engine.video_sources import BaseVideoSource, OpenCVCaptureSource, UPFallTrialSource
from app.services.catalog_service import CatalogService, combo_key
from app.services.experiment_service import ExperimentService


@dataclass
class EngineConfig:
    """Configuration for starting a StreamEngine inference session."""

    source_type: str = "upfall_trial"          # 'webcam' | 'file' | 'upfall_trial'
    model_type: str = "yolo"                   # 'yolo' | 'mediapipe'
    use_fe: bool = True                        # True | False
    checkpoint_name: Optional[str] = None
    webcam_id: int = 0
    video_path: Optional[str] = None
    trial_key: Optional[str] = None
    split: str = "test"
    fall_threshold: float = float(DEMO_CONFIG["fall_threshold"])
    fall_confirm_count: int = int(DEMO_CONFIG.get("fall_confirm_count", 2))
    latch_fall_alert: bool = bool(DEMO_CONFIG.get("latch_fall_alert", True))
    infer_stride: int = int(DEMO_CONFIG["infer_stride"])
    ema_alpha: float = float(DEMO_CONFIG["ema_alpha"])
    alert_hold_sec: float = float(DEMO_CONFIG["alert_hold_sec"])
    target_fps: float = 22.0
    loop: bool = True
    live_pose_on_trial: bool = False           # False = Fast Hybrid Mode (instant 25-30 FPS)
    yolo_weights: str = "yolo11m-pose.pt"
    mp_variant: str = "full"
    rot_tta: bool = False


class StreamEngine:
    """Thread-safe real-time HAR & Fall Detection orchestrator."""

    def __init__(
        self,
        registry: ModelRegistry,
        catalog_service: CatalogService,
        experiment_service: ExperimentService,
    ) -> None:
        self.registry = registry
        self.catalog_service = catalog_service
        self.experiment_service = experiment_service
        self.device = registry.device

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._model: Optional[HARBiLSTM] = None
        self._config = EngineConfig()
        self._alert_mgr = FallAlertManager()

        self._checkpoint_loaded = False
        self._checkpoint_name = ""
        self._checkpoint_meta: Dict[str, Any] = {}
        self._feature_dim = FEATURE_DIMS["yolo"]
        self._window_size = WINDOW_SIZE

        self._pose_buffer: Deque[np.ndarray] = collections.deque(maxlen=WINDOW_SIZE)
        self._attn_weights = np.zeros(WINDOW_SIZE, dtype=np.float32)

        self._is_running = False
        self._stream_version = 0
        self._frame_idx = 0
        self._total_frames = 0
        self._fps = 0.0
        self._source_label = "Idle"
        self._ground_truth_class: Optional[str] = None
        self._last_error: Optional[str] = None

        self._latest_jpeg: bytes = make_standby_jpeg()
        self._frame_seq: int = 1

    # -- Public Lifecycle API -----------------------------------------------

    def start(self, config: EngineConfig) -> Dict[str, Any]:
        """Stop any running stream, fetch cached BiLSTM, and launch worker thread."""
        self.stop()

        model, meta, ckpt_loaded, ckpt_name = self.registry.get_bilstm(
            model_type=config.model_type,
            use_fe=config.use_fe,
            checkpoint_name=config.checkpoint_name,
        )

        expected_dim = (FEATURE_DIMS if config.use_fe else RAW_FEATURE_DIMS)[config.model_type]
        if int(meta["input_dim"]) != expected_dim:
            raise ValueError(
                f"Checkpoint input dimension {meta['input_dim']} does not match expected {expected_dim}."
            )

        resolved_cfg = EngineConfig(**asdict(config))
        window_size = int(meta["window_size"])
        if window_size <= 0:
            raise ValueError("Checkpoint window_size must be positive.")

        bench_map = self.experiment_service.get_combo_benchmark_map()
        combo_bench = bench_map.get(combo_key(resolved_cfg.model_type, resolved_cfg.use_fe)) or {}
        ckpt_meta = {
            "epoch": meta.get("epoch"),
            "val_macro_f1": meta.get("val_macro_f1"),
            "val_accuracy": meta.get("val_accuracy"),
            "val_loss": meta.get("val_loss"),
            "training_hyperparameters": meta.get("training_hyperparameters"),
            "test_accuracy_pct": combo_bench.get("overall_accuracy_pct"),
            "test_macro_f1_pct": combo_bench.get("macro_f1_pct"),
            "test_fall_f1_pct": combo_bench.get("fall_f1_pct"),
            "num_params": combo_bench.get("num_params"),
        }

        with self._frame_cond:
            self._model = model
            self._config = resolved_cfg
            self._checkpoint_loaded = ckpt_loaded
            self._checkpoint_name = ckpt_name
            self._checkpoint_meta = ckpt_meta
            self._feature_dim = int(meta["input_dim"])
            self._window_size = window_size
            self._pose_buffer = collections.deque(maxlen=window_size)
            self._attn_weights = np.zeros(window_size, dtype=np.float32)

            self._alert_mgr.configure(
                fall_threshold=resolved_cfg.fall_threshold,
                fall_confirm_count=resolved_cfg.fall_confirm_count,
                latch_fall_alert=resolved_cfg.latch_fall_alert,
                ema_alpha=resolved_cfg.ema_alpha,
                alert_hold_sec=resolved_cfg.alert_hold_sec,
            )

            self._stream_version += 1
            self._frame_idx = 0
            self._total_frames = 0
            self._fps = 0.0
            self._ground_truth_class = None
            self._last_error = None
            self._source_label = resolved_cfg.trial_key or resolved_cfg.source_type
            self._is_running = True
            self._publish_jpeg_unlocked(
                make_standby_jpeg(
                    title="STARTING STREAM...",
                    subtitle=f"{resolved_cfg.model_type.upper()} | FE={resolved_cfg.use_fe}",
                )
            )

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_worker, name="HARStreamWorker", daemon=True)
        self._thread.start()
        return self.get_telemetry()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=15.0)
        self._thread = None
        with self._frame_cond:
            self._is_running = False
            if self._last_error is None:
                self._publish_jpeg_unlocked(
                    make_standby_jpeg(
                        title="STREAM STOPPED",
                        subtitle="Ready. Select configuration and press Start.",
                    )
                )
        return self.get_telemetry()

    def reset_alert(self) -> Dict[str, Any]:
        """Acknowledge and clear latched fall alert without stopping the stream."""
        with self._lock:
            self._alert_mgr.reset_alert_only()
        return self.get_telemetry()

    def clear_logs(self) -> None:
        with self._lock:
            self._alert_mgr.clear_logs()

    def iter_mjpeg_frames(self) -> Iterator[bytes]:
        """
        Event-driven MJPEG generator: blocks on Condition until a new frame_seq arrives
        (or sends a keepalive every 1.0s when idle) instead of blind busy-sleeping.
        """
        last_seq = -1
        try:
            while True:
                with self._frame_cond:
                    if self._frame_seq == last_seq:
                        self._frame_cond.wait(timeout=1.0)
                    jpeg_bytes = self._latest_jpeg
                    last_seq = self._frame_seq
                if jpeg_bytes:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                    )
        except (GeneratorExit, BrokenPipeError, ConnectionResetError):
            return

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            prob_snap = self._alert_mgr.get_probabilities_snapshot()
            return {
                "is_running": self._is_running,
                "stream_version": self._stream_version,
                "device": self.device,
                "fps": round(float(self._fps), 2),
                "frame_idx": int(self._frame_idx),
                "total_frames": int(self._total_frames),
                "buffer_size": len(self._pose_buffer),
                "window_size": int(self._window_size),
                "model_type": self._config.model_type,
                "use_fe": bool(self._config.use_fe),
                "feature_dim": int(self._feature_dim),
                "checkpoint_name": self._checkpoint_name,
                "checkpoint_loaded": self._checkpoint_loaded,
                "checkpoint_meta": dict(self._checkpoint_meta),
                "source_type": self._config.source_type,
                "source_label": self._source_label,
                "ground_truth_class": self._ground_truth_class,
                "probs": prob_snap["probs"],
                "probs_list": prob_snap["probs_list"],
                "predicted_class": prob_snap["predicted_class"],
                "predicted_prob": prob_snap["predicted_prob"],
                "fall_prob": prob_snap["fall_prob"],
                "fall_threshold": round(float(self._config.fall_threshold), 3),
                "fall_confirm_count": int(self._config.fall_confirm_count),
                "latch_fall_alert": bool(self._config.latch_fall_alert),
                "is_fall_alert": bool(self._alert_mgr.is_alert_active()),
                "fall_latched": bool(self._alert_mgr.fall_latched),
                "fall_latch_frame": self._alert_mgr.fall_latch_frame,
                "fall_latch_prob": round(float(self._alert_mgr.fall_latch_prob), 4),
                "fall_latch_time": self._alert_mgr.fall_latch_time,
                "attn_weights": [round(float(w), 4) for w in self._attn_weights.tolist()],
                "fall_logs": list(self._alert_mgr.fall_logs),
                "last_error": self._last_error,
            }

    # -- Internal Worker & Lock-Free Inference ------------------------------

    def _publish_jpeg_unlocked(self, jpeg_bytes: bytes) -> None:
        if jpeg_bytes:
            self._latest_jpeg = jpeg_bytes
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def _set_error(self, message: str) -> None:
        with self._frame_cond:
            self._last_error = message
            self._is_running = False
            self._publish_jpeg_unlocked(
                make_standby_jpeg(title="STREAM ERROR", subtitle=message, is_error=True)
            )

    def _build_source(self, cfg: EngineConfig) -> BaseVideoSource:
        if cfg.source_type == "upfall_trial":
            rec = self.catalog_service.find_trial_record(
                model_type=cfg.model_type,
                trial_key=cfg.trial_key,
                split=cfg.split,
            )
            if rec is None:
                raise FileNotFoundError(f"Trial not found (trial_key={cfg.trial_key}, split={cfg.split}).")
            return UPFallTrialSource(
                trial_record=rec,
                model_type=cfg.model_type,
                registry=self.registry,
                live_pose_on_trial=cfg.live_pose_on_trial,
                yolo_weights=cfg.yolo_weights,
                mp_variant=cfg.mp_variant,
                rot_tta=cfg.rot_tta,
            )
        if cfg.source_type in ("webcam", "file"):
            return OpenCVCaptureSource(
                source_type=cfg.source_type,
                registry=self.registry,
                model_type=cfg.model_type,
                webcam_id=cfg.webcam_id,
                video_path=cfg.video_path,
                yolo_weights=cfg.yolo_weights,
                mp_variant=cfg.mp_variant,
                rot_tta=cfg.rot_tta,
            )
        raise ValueError(f"Unsupported source_type: {cfg.source_type}")

    def _infer_lock_free(
        self,
        fused_window: np.ndarray,
        model: HARBiLSTM,
        cfg: EngineConfig,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Run extract_features + BiLSTM completely outside self._lock."""
        feats = extract_features(
            fused_window,
            model_type=cfg.model_type,
            use_fe=cfg.use_fe,
        )
        x_tensor = torch.from_numpy(feats).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            logits, attn_weights = model(x_tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        attn_np = (
            attn_weights.squeeze(0).detach().cpu().numpy().astype(np.float32)
            if attn_weights is not None
            else None
        )
        return probs, attn_np

    def _run_worker(self) -> None:
        cfg = self._config
        model = self._model
        model_tag = f"{cfg.model_type.upper()} ({'FE' if cfg.use_fe else 'No-FE'})"
        source: Optional[BaseVideoSource] = None

        try:
            source = self._build_source(cfg)
            with self._lock:
                self._total_frames = source.total_frames
                self._ground_truth_class = source.ground_truth_class
                self._source_label = source.source_label

            target_dt = (1.0 / cfg.target_fps) if cfg.target_fps > 0 else 0.0
            ema_fps = 0.0
            local_buffer: Deque[np.ndarray] = collections.deque(maxlen=self._window_size)
            local_frame_idx = 0
            has_first_pred = False

            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                ok, pose_frame, display_bgr = source.read_step()
                if not ok or pose_frame is None or display_bgr is None:
                    if cfg.loop and source.reset():
                        local_buffer.clear()
                        local_frame_idx = 0
                        has_first_pred = False
                        with self._lock:
                            self._pose_buffer.clear()
                            self._frame_idx = 0
                            self._attn_weights.fill(0.0)
                            self._alert_mgr.reset_predictions_and_alert()
                        continue
                    break

                local_frame_idx += 1
                local_buffer.append(pose_frame)
                buf_len = len(local_buffer)

                should_infer = (
                    buf_len == self._window_size
                    and (local_frame_idx % max(1, cfg.infer_stride) == 0 or not has_first_pred)
                )

                raw_probs: Optional[np.ndarray] = None
                attn_np: Optional[np.ndarray] = None
                if should_infer and model is not None:
                    fused_window = np.array(local_buffer, dtype=np.float32)
                    raw_probs, attn_np = self._infer_lock_free(fused_window, model, cfg)
                    has_first_pred = True

                # Brief locked state update (< 0.05ms)
                with self._lock:
                    self._frame_idx = local_frame_idx
                    self._pose_buffer.append(pose_frame)
                    if attn_np is not None:
                        self._attn_weights = attn_np
                    alert_snap = self._alert_mgr.update(
                        raw_probs=raw_probs,
                        frame_idx=local_frame_idx,
                        source_label=source.source_label,
                        model_tag=model_tag,
                    )
                    cur_fps = self._fps

                hud_snapshot = {
                    **alert_snap,
                    "fps": cur_fps,
                    "buffer_size": buf_len,
                    "window_size": self._window_size,
                    "model_type": cfg.model_type,
                    "use_fe": cfg.use_fe,
                    "feature_dim": self._feature_dim,
                    "ground_truth_class": source.ground_truth_class,
                }
                annotated = draw_hud_overlay(display_bgr, hud_snapshot)
                jpeg_bytes = encode_jpeg(annotated, quality=82)
                with self._frame_cond:
                    self._publish_jpeg_unlocked(jpeg_bytes)

                elapsed = time.perf_counter() - t0
                if target_dt > 0 and elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
                dt = max(1e-4, time.perf_counter() - t0)
                inst_fps = 1.0 / dt
                ema_fps = inst_fps if ema_fps == 0.0 else (0.2 * inst_fps + 0.8 * ema_fps)
                with self._lock:
                    self._fps = ema_fps

        except Exception as exc:
            self._set_error(f"{type(exc).__name__}: {exc}")
        finally:
            if source is not None:
                source.close()
            with self._lock:
                self._is_running = False
