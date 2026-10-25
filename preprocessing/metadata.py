# -*- coding: utf-8 -*-
"""
metadata.py
-----------
Walk through `UP_fall_dataset/` and write a `metadata.csv` inside every
trial folder.

Layout assumed (mirrors what `transform_img.py` produces):
    UP_fall_dataset/Subject{N}/Activity{M}/Trial{K}/Camera{L}/frame_NNNN.jpg

The CSV inside each Trial folder has one row per Camera found
(1 or 2 rows). Missing Trial / Camera sub-folders are skipped silently.

Columns
-------
subject_id     : integer id of the subject
activity_id    : original activity id (1-11)
activity_name  : human readable name from the UP-Fall activity map
label          : coarse label after grouping the 5 fall activities
trial_id       : trial number (1-3)
camera_id      : camera number (1 or 2)
frame_count    : number of frame_*.jpg files in the camera folder
frame_dir      : absolute path to the camera folder containing the frames
split          : 'train' / 'val' / 'test' assigned by subject_id range

Train / Val / Test split (fixed, by subject id, 17 subjects total):
    train : Subject  1 - 12
    val   : Subject 13 - 15
    test  : Subject 16 - 17

Run with:
    python metadata.py
"""

import os
import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
WORKSPACE = Path(__file__).resolve().parent
DATASET_DIR = WORKSPACE.parent / "UP_fall_dataset"

# Activity mapping for the UP-Fall Detection Dataset (11 activities).
#   id -> (name, coarse label)
ACTIVITY_MAP: Dict[int, tuple] = {
    1:  ("fall_using_hands",   "fall"),
    2:  ("fall_using_knees",   "fall"),
    3:  ("back_fall",          "fall"),
    4:  ("side_fall",          "fall"),
    5:  ("back_fall_chair",    "fall"),
    6:  ("walking",            "non_fall"),
    7:  ("standing",           "non_fall"),
    8:  ("sitting",            "non_fall"),
    9:  ("picking_up",         "non_fall"),
    10: ("jumping",            "non_fall"),
    11: ("lying",              "non_fall"),
}

# Subject-based split (inclusive). Subjects are 1-indexed.
SPLIT_RANGES = {
    "train": (1, 12),
    "val":   (13, 15),
    "test":  (16, 17),
}

CSV_COLUMNS: List[str] = [
    "subject_id",
    "activity_id",
    "activity_name",
    "label",
    "trial_id",
    "camera_id",
    "frame_count",
    "frame_dir",
    "split",
]

# Frame files we recognise. transform_img.py produces jpg frames, but
# we tolerate png/tif as well in case a future transform uses them.
FRAME_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("metadata")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_subject_id(folder_name: str) -> Optional[int]:
    """Parse 'Subject7' -> 7, returns None if the name does not match."""
    if not folder_name.startswith("Subject"):
        return None
    tail = folder_name[len("Subject"):]
    if not tail.isdigit():
        return None
    return int(tail)


def parse_activity_id(folder_name: str) -> Optional[int]:
    """Parse 'Activity3' -> 3, returns None if the name does not match."""
    if not folder_name.startswith("Activity"):
        return None
    tail = folder_name[len("Activity"):]
    if not tail.isdigit():
        return None
    return int(tail)


def parse_trial_id(folder_name: str) -> Optional[int]:
    """Parse 'Trial2' -> 2, returns None if the name does not match."""
    if not folder_name.startswith("Trial"):
        return None
    tail = folder_name[len("Trial"):]
    if not tail.isdigit():
        return None
    return int(tail)


def parse_camera_id(folder_name: str) -> Optional[int]:
    """Parse 'Camera1' -> 1, returns None if the name does not match."""
    if not folder_name.startswith("Camera"):
        return None
    tail = folder_name[len("Camera"):]
    if not tail.isdigit():
        return None
    return int(tail)


def split_for_subject(subject_id: int) -> Optional[str]:
    """Return the split name for a given subject id, or None if out of range."""
    for split_name, (lo, hi) in SPLIT_RANGES.items():
        if lo <= subject_id <= hi:
            return split_name
    return None


def count_frames(camera_dir: Path) -> int:
    """Count image files inside `camera_dir` (non-recursive)."""
    if not camera_dir.is_dir():
        return 0
    return sum(
        1 for p in camera_dir.iterdir()
        if p.is_file() and p.suffix.lower() in FRAME_EXTENSIONS
    )


def write_csv(trial_dir: Path, rows: List[dict]) -> None:
    """Write `rows` to `trial_dir/metadata.csv`."""
    csv_path = trial_dir / "metadata.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    log.info("Wrote %d row(s) -> %s", len(rows), csv_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_dataset() -> int:
    """Walk the dataset tree and write per-trial metadata.csv files.

    Returns the number of trial CSVs written.
    """
    if not DATASET_DIR.is_dir():
        log.error("Dataset directory not found: %s", DATASET_DIR)
        return 0

    total_trials = 0
    skipped_unknown_activity = 0
    skipped_no_camera = 0
    skipped_out_of_split = 0

    # Iterate subjects 1..17 deterministically.
    for subject_id in range(SPLIT_RANGES["train"][0],
                            SPLIT_RANGES["test"][1] + 1):
        split = split_for_subject(subject_id)
        if split is None:
            continue

        subject_dir = DATASET_DIR / f"Subject{subject_id}"
        if not subject_dir.is_dir():
            log.warning("Missing subject folder: %s", subject_dir)
            continue

        for activity_dir in sorted(subject_dir.iterdir(), key=lambda p: p.name):
            if not activity_dir.is_dir():
                continue
            activity_id = parse_activity_id(activity_dir.name)
            if activity_id is None or activity_id not in ACTIVITY_MAP:
                skipped_unknown_activity += 1
                log.warning(
                    "Unknown activity folder, skipping: %s", activity_dir.name
                )
                continue

            activity_name, label = ACTIVITY_MAP[activity_id]

            for trial_dir in sorted(activity_dir.iterdir(),
                                    key=lambda p: p.name):
                if not trial_dir.is_dir():
                    continue
                trial_id = parse_trial_id(trial_dir.name)
                if trial_id is None:
                    log.warning(
                        "Unexpected trial folder, skipping: %s",
                        trial_dir.name,
                    )
                    continue

                # Collect rows for every Camera* sub-folder in this trial.
                rows: List[dict] = []
                for camera_dir in sorted(trial_dir.iterdir(),
                                         key=lambda p: p.name):
                    if not camera_dir.is_dir():
                        continue
                    camera_id = parse_camera_id(camera_dir.name)
                    if camera_id is None:
                        log.warning(
                            "Unexpected camera folder, skipping: %s",
                            camera_dir.name,
                        )
                        continue

                    rows.append({
                        "subject_id":    subject_id,
                        "activity_id":   activity_id,
                        "activity_name": activity_name,
                        "label":         label,
                        "trial_id":      trial_id,
                        "camera_id":     camera_id,
                        "frame_count":   count_frames(camera_dir),
                        # Absolute path so the CSV is self-contained.
                        "frame_dir":     str(camera_dir.resolve()),
                        "split":         split,
                    })

                if not rows:
                    skipped_no_camera += 1
                    log.warning(
                        "No camera sub-folder found in %s, skipping",
                        trial_dir,
                    )
                    continue

                write_csv(trial_dir, rows)
                total_trials += 1

    log.info("Done. Wrote %d trial CSV(s).", total_trials)
    if skipped_unknown_activity:
        log.info("Skipped %d unknown activity folder(s).",
                 skipped_unknown_activity)
    if skipped_no_camera:
        log.info("Skipped %d trial(s) with no camera sub-folder.",
                 skipped_no_camera)
    if skipped_out_of_split:
        log.info("Skipped %d subject(s) outside the split range.",
                 skipped_out_of_split)
    return total_trials


def main() -> None:
    build_dataset()


if __name__ == "__main__":
    main()
