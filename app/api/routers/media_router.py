"""
app/api/routers/media_router.py

Handles video file uploads for offline demo playback.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Dict

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

router = APIRouter(prefix="/api/media", tags=["Media"])

UPLOAD_TMP_DIR = Path(tempfile.gettempdir()) / "har_demo_uploads"
UPLOAD_TMP_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _copy_upload(source: Any, destination: Path) -> None:
    with destination.open("wb") as output:
        shutil.copyfileobj(source, output)


@router.post("/upload")
async def upload_video(file: UploadFile = File(...)) -> Dict[str, str]:
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    if suffix.lower() not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=415, detail="Unsupported video format.")

    dest = UPLOAD_TMP_DIR / f"uploaded_{time.time_ns()}{suffix.lower()}"
    try:
        await run_in_threadpool(_copy_upload, file.file, dest)
    except OSError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="Could not store uploaded video.") from exc
    finally:
        await file.close()

    return {
        "video_path": str(dest),
        "filename": Path(file.filename or dest.name).name,
    }
