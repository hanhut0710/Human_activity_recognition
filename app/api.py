"""
app/api.py

FastAPI Backend for Real-time Human Activity Recognition & Fall Detection Demo.
Exposes MJPEG video stream (/api/video_feed) and lightweight telemetry (/api/telemetry)
so Streamlit displays video at >= 20 FPS without sending raw images back and forth.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import os
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.Config import DEMO_CONFIG
from app.engine.experiment_loader import (
    load_evaluation_bundle,
    load_training_bundle,
    load_tuning_bundle,
    resolve_experiment_figure,
)
from app.engine.har_engine import EngineConfig, HAREngine, get_available_catalog


# ==================== REQUEST SCHEMAS ====================

class StartRequest(BaseModel):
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
    infer_stride: int = Field(default=int(DEMO_CONFIG["infer_stride"]), ge=1, le=18)
    ema_alpha: float = Field(default=float(DEMO_CONFIG["ema_alpha"]), ge=0.05, le=1.0)
    alert_hold_sec: float = Field(default=float(DEMO_CONFIG["alert_hold_sec"]), ge=0.5, le=15.0)
    target_fps: float = Field(default=22.0, ge=0.0, le=120.0)
    loop: bool = True
    yolo_weights: str = "yolo11m-pose.pt"
    mp_variant: Literal["lite", "full", "heavy"] = "full"
    rot_tta: bool = False


# ==================== APP & ENGINE LIFECYCLE ====================

engine = HAREngine()
UPLOAD_TMP_DIR = Path(tempfile.gettempdir()) / "har_demo_uploads"
UPLOAD_TMP_DIR.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    engine.stop()


app = FastAPI(
    title="Real-time HAR & Fall Detection API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _copy_upload(source: Any, destination: Path) -> None:
    with destination.open("wb") as output:
        shutil.copyfileobj(source, output)


# ==================== MJPEG STREAM GENERATOR ====================

def _mjpeg_frame_generator():
    """Yield multipart JPEG frames continuously for <img src='.../video_feed'>."""
    try:
        while True:
            jpeg_bytes = engine.get_latest_jpeg()
            if jpeg_bytes:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                )
            time.sleep(0.03)
    except (GeneratorExit, BrokenPipeError, ConnectionResetError):
        return


# ==================== CORE ENDPOINTS ====================

@app.get("/health")
@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "device": engine.device}


@app.get("/api/catalog")
def catalog() -> Dict[str, Any]:
    return get_available_catalog()


@app.post("/start")
@app.post("/api/start")
def start_stream(req: StartRequest) -> Dict[str, Any]:
    if req.source_type == "file":
        if not req.video_path or not Path(req.video_path).is_file():
            raise HTTPException(status_code=400, detail="A valid video_path is required for file sources.")
    if req.source_type == "upfall_trial" and not req.trial_key and req.split not in {"train", "valid", "test"}:
        raise HTTPException(status_code=400, detail="A valid UP-Fall split or trial_key is required.")

    try:
        cfg = EngineConfig(
            source_type=req.source_type,
            model_type=req.model_type,
            use_fe=req.use_fe,
            checkpoint_name=req.checkpoint_name,
            webcam_id=req.webcam_id,
            video_path=req.video_path,
            trial_key=req.trial_key,
            split=req.split,
            fall_threshold=req.fall_threshold,
            infer_stride=req.infer_stride,
            ema_alpha=req.ema_alpha,
            alert_hold_sec=req.alert_hold_sec,
            target_fps=req.target_fps,
            loop=req.loop,
            yolo_weights=req.yolo_weights,
            mp_variant=req.mp_variant,
            rot_tta=req.rot_tta,
        )
        telemetry = engine.start(cfg)
        return {"status": "started", "telemetry": telemetry}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/video_feed")
@app.get("/api/video_feed")
def video_feed():
    return StreamingResponse(
        _mjpeg_frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/telemetry")
@app.get("/api/telemetry")
def telemetry() -> Dict[str, Any]:
    return engine.get_telemetry()


@app.post("/stop")
@app.post("/api/stop")
def stop_stream() -> Dict[str, Any]:
    state = engine.stop()
    return {"status": "stopped", "telemetry": state}


@app.post("/api/clear_logs")
def clear_logs() -> Dict[str, str]:
    engine.clear_logs()
    return {"status": "cleared"}


@app.post("/api/upload_video")
async def upload_video(file: UploadFile = File(...)) -> Dict[str, str]:
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    if suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(status_code=415, detail="Unsupported video format.")

    dest = UPLOAD_TMP_DIR / f"uploaded_{time.time_ns()}{suffix.lower()}"
    try:
        await run_in_threadpool(_copy_upload, file.file, dest)
    except OSError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="Could not store uploaded video.") from exc
    finally:
        await file.close()

    return {"video_path": str(dest), "filename": Path(file.filename or dest.name).name}


# ==================== EXPERIMENT & ABLATION ENDPOINTS ====================

@app.get("/api/experiments/evaluation")
def experiments_evaluation() -> Dict[str, Any]:
    return load_evaluation_bundle()


@app.get("/api/experiments/training")
def experiments_training() -> Dict[str, Any]:
    return load_training_bundle()


@app.get("/api/experiments/tuning")
def experiments_tuning() -> Dict[str, Any]:
    return load_tuning_bundle()


@app.get("/api/experiments/figure/{figure_name}")
def experiments_figure(figure_name: str):
    fig_path = resolve_experiment_figure(figure_name)
    if fig_path is None:
        raise HTTPException(status_code=404, detail=f"Figure not found: {figure_name}")
    return FileResponse(fig_path, media_type="image/png")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.api:app",
        host="0.0.0.0",
        port=int(DEMO_CONFIG["fastapi_port"]),
        reload=False,
    )

