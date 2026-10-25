# -*- coding: utf-8 -*-
"""
transform_img.py
----------------
Watches HAR_UP_images/ for newly downloaded zip files (produced by
cameraDownloader_pydrive.py) and converts their contents into JPG images
inside UP_fall_dataset/.

For each zip file (e.g. Subject1Activity1Trial1Camera1.zip):
  1. Wait until the file size is stable (download completed).
  2. Extract it into a temporary folder.
  3. For every image inside:
       - Open with Pillow (any format: PNG / BMP / TIFF / JPEG / ...).
       - Convert to RGB.
       - Resize to 224 x 224 (LANCZOS resampling).
       - Save as JPG (quality = 85) as frame_NNNN.jpg, where NNNN is the
         zero-padded 1-based index (kept sorted by filename so that the
         frame order matches the alphabetical frame order in the zip).
  4. Mirror the directory layout into UP_fall_dataset/:
         Subject{i}/Activity{j}/Trial{k}/Camera{l}/frame_NNNN.jpg
  5. Overwrite any previously generated JPG (safe to re-run).
  6. On success -> remove the file (deletes the zip to free disk).
  7. On failure -> log the error and keep the zip; the next watchdog
     event will retry.
  8. Loop forever, waiting for new zips.

Run with:
    python transform_img.py

Stop with Ctrl+C.
"""

import os
import re
import sys
import time
import shutil
import zipfile
import logging
import tempfile
from pathlib import Path

from PIL import Image

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
except ImportError:
    sys.stderr.write(
        "ERROR: 'watchdog' is not installed.\n"
        "Install it with:  pip install watchdog Pillow\n"
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
WORKSPACE = Path(__file__).resolve().parent
SOURCE_DIR = WORKSPACE / "HAR_UP_images"          # where cameraDownloader saves zips
OUTPUT_DIR = WORKSPACE / "UP_fall_dataset"       # where JPGs are written
TEMP_ROOT = Path(tempfile.gettempdir()) / "har_up_tr_extract"

RESIZE_SIZE = (224, 224)
JPG_QUALITY = 85

# Wait until the file size has been stable for STABLE_SECONDS before
# treating the download as finished.
STABLE_SECONDS = 7.0
STABLE_POLL_INTERVAL = 1.0

# Regex that captures Subject/Activity/Trial/Camera numbers from a zip
# name like "Subject1Activity2Trial3Camera1.zip".
ZIP_PATTERN = re.compile(
    r"Subject(?P<sub>\d+)Activity(?P<act>\d+)Trial(?P<trl>\d+)Camera(?P<cam>\d+)\.zip$",
    re.IGNORECASE,
)

# Image extensions we know how to open with Pillow.
IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff",
    ".webp", ".ppm", ".pgm", ".pbm", ".gif",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("transform_img")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def wait_until_size_stable(zip_path: Path) -> bool:
    """Return True once zip_path's size stops changing for STABLE_SECONDS.
    Returns False if the file disappears while we are watching it."""
    last_size = -1
    stable_since = None
    while True:
        if not zip_path.exists():
            return False
        try:
            current_size = zip_path.stat().st_size
        except OSError:
            return False

        if current_size != last_size:
            last_size = current_size
            stable_since = time.time()
        else:
            if stable_since is None:
                stable_since = time.time()
            if time.time() - stable_since >= STABLE_SECONDS:
                return True

        time.sleep(STABLE_POLL_INTERVAL)


def process_zip(zip_path: Path) -> bool:
    """Extract, convert, resize and save all images from a single zip.
    Returns True on success (zip deleted) or False on failure (zip kept)."""
    match = ZIP_PATTERN.search(zip_path.name)
    if not match:
        log.warning("Skipping file with unexpected name: %s", zip_path.name)
        return False

    sub = match.group("sub")
    act = match.group("act")
    trl = match.group("trl")
    cam = match.group("cam")

    out_dir = OUTPUT_DIR / f"Subject{sub}" / f"Activity{act}" / f"Trial{trl}" / f"Camera{cam}"
    ensure_dir(out_dir)

    # Per-zip working folder so concurrent workers (if ever added) do not
    # collide. We delete it again on success.
    work_dir = TEMP_ROOT / f"S{sub}A{act}T{trl}C{cam}_{int(time.time())}"
    ensure_dir(work_dir)

    log.info("Processing %s -> %s", zip_path.relative_to(WORKSPACE),
             out_dir.relative_to(WORKSPACE))

    try:
        # 1. Extract
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(work_dir)
        except zipfile.BadZipFile as e:
            log.error("Bad zip %s: %s", zip_path.name, e)
            return False

        # 2. Collect image files (recursively, in case zip has subfolders)
        image_files = []
        for root, _, files in os.walk(work_dir):
            for fname in files:
                if Path(fname).suffix.lower() in IMAGE_EXTS:
                        image_files.append(Path(root) / fname)
        image_files.sort()  # alphabetical -> frame order

        if not image_files:
            log.warning("No images found inside %s", zip_path.name)
            # Still consider it handled so the zip does not stay forever.
            return True

        # 3. Resize + convert to JPG
        width = max(4, len(str(len(image_files))))
        for idx, img_path in enumerate(image_files, start=1):
            try:
                with Image.open(img_path) as im:
                    im = im.convert("RGB")
                    im = im.resize(RESIZE_SIZE, Image.Resampling.LANCZOS)
                    out_name = f"frame_{str(idx).zfill(width)}.jpg"
                    im.save(out_dir / out_name, "JPEG",
                            quality=JPG_QUALITY, optimize=True)
            except Exception as e:
                log.error("Failed to convert %s: %s", img_path.name, e)
                return False

        log.info("Wrote %d JPG(s) to %s", len(image_files),
                 out_dir.relative_to(WORKSPACE))
        return True

    finally:
        # Always clean the temp extraction folder.
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


def handle_zip(zip_path: Path) -> None:
    """Top-level handler: waits for stability, processes, then deletes."""
    if not wait_until_size_stable(zip_path):
        log.warning("File disappeared before it stabilised: %s", zip_path.name)
        return

    success = process_zip(zip_path)
    if success:
        try:
            zip_path.unlink()
            log.info("Deleted %s", zip_path.name)
        except OSError as e:
            log.error("Could not delete %s: %s", zip_path.name, e)
    else:
        log.warning("Keeping %s for retry", zip_path.name)


# ---------------------------------------------------------------------------
# Watchdog handler
# ---------------------------------------------------------------------------
class ZipHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() == ".zip":
            log.info("Detected new zip: %s", path.name)
            # Run on the main thread (watchdog delivers on its own thread
            # already, but we keep things simple).
            handle_zip(path)

    def on_moved(self, event):
        # PyDrive may write via temp + rename; treat a move-into as a
        # creation event too.
        if event.is_directory:
            return
        dest = Path(event.dest_path)
        if dest.suffix.lower() == ".zip":
            log.info("Detected moved-in zip: %s", dest.name)
            handle_zip(dest)


def scan_existing_zips() -> None:
    """On startup, process any zips that already exist (e.g. left over
    from a previous run that crashed before deleting)."""
    if not SOURCE_DIR.exists():
        return
    for zip_path in sorted(SOURCE_DIR.rglob("*.zip")):
        log.info("Startup scan found: %s", zip_path.relative_to(WORKSPACE))
        handle_zip(zip_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ensure_dir(SOURCE_DIR)
    ensure_dir(OUTPUT_DIR)
    ensure_dir(TEMP_ROOT)

    log.info("Workspace : %s", WORKSPACE)
    log.info("Watching  : %s", SOURCE_DIR)
    log.info("Output to : %s", OUTPUT_DIR)
    log.info("Resize    : %s, JPG quality=%d",
             "x".join(str(s) for s in RESIZE_SIZE), JPG_QUALITY)

    # Pick up anything that was already there.
    scan_existing_zips()

    handler = ZipHandler()
    observer = Observer()
    observer.schedule(handler, str(SOURCE_DIR), recursive=True)
    observer.start()

    log.info("Listening... press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        log.info("Stopping...")
    finally:
        observer.stop()
        observer.join()


if __name__ == "__main__":
    main()