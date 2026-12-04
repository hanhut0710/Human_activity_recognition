"""
app/api/routers/stream_router.py

Endpoints controlling the real-time HAR & Fall Detection inference stream,
MJPEG video feed, telemetry polling, alert acknowledgement, and log clearing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.api.deps import get_stream_engine
from app.api.schemas.stream_schema import StartStreamRequest
from app.engine.stream_engine import EngineConfig, StreamEngine

router = APIRouter(prefix="/api/stream", tags=["Stream"])


@router.post("/start")
def start_stream(
    req: StartStreamRequest,
    engine: StreamEngine = Depends(get_stream_engine),
) -> Dict[str, Any]:
    if req.source_type == "file":
        if not req.video_path or not Path(req.video_path).is_file():
            raise HTTPException(status_code=400, detail="A valid video_path is required for file sources.")
    if req.source_type == "upfall_trial" and not req.trial_key and req.split not in {"train", "valid", "test"}:
        raise HTTPException(status_code=400, detail="A valid UP-Fall split or trial_key is required.")

    try:
        cfg = EngineConfig(**req.model_dump())
        telemetry = engine.start(cfg)
        return {"status": "started", "telemetry": telemetry}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/stop")
def stop_stream(engine: StreamEngine = Depends(get_stream_engine)) -> Dict[str, Any]:
    state = engine.stop()
    return {"status": "stopped", "telemetry": state}


@router.post("/reset-alert")
def reset_alert(engine: StreamEngine = Depends(get_stream_engine)) -> Dict[str, Any]:
    state = engine.reset_alert()
    return {"status": "alert_reset", "telemetry": state}


@router.post("/clear-logs")
def clear_logs(engine: StreamEngine = Depends(get_stream_engine)) -> Dict[str, str]:
    engine.clear_logs()
    return {"status": "cleared"}


@router.get("/telemetry")
def get_telemetry(engine: StreamEngine = Depends(get_stream_engine)) -> Dict[str, Any]:
    return engine.get_telemetry()


@router.get("/video-feed")
def get_video_feed(engine: StreamEngine = Depends(get_stream_engine)) -> StreamingResponse:
    return StreamingResponse(
        engine.iter_mjpeg_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )
