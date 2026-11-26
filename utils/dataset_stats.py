# -*- coding: utf-8 -*-
"""
dataset_stats.py
----------------
Thống kê và trực quan hóa phân bố nhãn activity (`act`) và tỷ lệ `fall` / `non_fall`
trong `UP_fall_dataset`.

Usage:
    # Chạy trực tiếp từ terminal (in thống kê + hiển thị biểu đồ)
    python utils/dataset_stats.py

    # Lưu biểu đồ ra file PNG
    python utils/dataset_stats.py --output notebook/images/dataset_stats.png

    # Thống kê theo số frame hoặc số camera sequence thay vì số trial
    python utils/dataset_stats.py --unit frame
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt

from preprocessing.metadata import (
    ACTIVITY_MAP,
    DATASET_DIR,
    count_frames,
    parse_activity_id,
    parse_camera_id,
    parse_subject_id,
    parse_trial_id,
    split_for_subject,
)


def _iter_dataset_rows(dataset_dir: Path) -> List[dict]:
    """Đọc toàn bộ metadata từ các file `metadata.csv` (fallback quét thư mục nếu thiếu)."""
    rows: List[dict] = []
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    csv_files = sorted(dataset_dir.glob("Subject*/Activity*/Trial*/metadata.csv"))
    if csv_files:
        for csv_path in csv_files:
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    rows.append({
                        "subject_id": int(row["subject_id"]),
                        "activity_id": int(row["activity_id"]),
                        "activity_name": row["activity_name"],
                        "label": row["label"],
                        "trial_id": int(row["trial_id"]),
                        "camera_id": int(row["camera_id"]),
                        "frame_count": int(row["frame_count"]),
                        "split": row.get("split") or split_for_subject(int(row["subject_id"])) or "unknown",
                    })
        return rows

    # Fallback: quét cấu trúc thư mục Subject*/Activity*/Trial*/Camera*
    for subject_dir in sorted(dataset_dir.iterdir(), key=lambda p: p.name):
        if not subject_dir.is_dir():
            continue
        subject_id = parse_subject_id(subject_dir.name)
        if subject_id is None:
            continue
        split = split_for_subject(subject_id) or "unknown"

        for activity_dir in sorted(subject_dir.iterdir(), key=lambda p: p.name):
            if not activity_dir.is_dir():
                continue
            activity_id = parse_activity_id(activity_dir.name)
            if activity_id is None or activity_id not in ACTIVITY_MAP:
                continue
            activity_name, label = ACTIVITY_MAP[activity_id]

            for trial_dir in sorted(activity_dir.iterdir(), key=lambda p: p.name):
                if not trial_dir.is_dir():
                    continue
                trial_id = parse_trial_id(trial_dir.name)
                if trial_id is None:
                    continue

                for cam_dir in sorted(trial_dir.iterdir(), key=lambda p: p.name):
                    if not cam_dir.is_dir():
                        continue
                    camera_id = parse_camera_id(cam_dir.name)
                    if camera_id is None:
                        continue
                    rows.append({
                        "subject_id": subject_id,
                        "activity_id": activity_id,
                        "activity_name": activity_name,
                        "label": label,
                        "trial_id": trial_id,
                        "camera_id": camera_id,
                        "frame_count": count_frames(cam_dir),
                        "split": split,
                    })

    return rows


def collect_dataset_stats(dataset_dir: str | Path = DATASET_DIR) -> dict:
    """
    Tổng hợp thống kê số lượng trial, camera sequence và frame theo từng activity
    và theo nhãn `fall` / `non_fall`.
    """
    dataset_path = Path(dataset_dir)
    rows = _iter_dataset_rows(dataset_path)

    act_trials: Dict[int, set] = defaultdict(set)
    act_cameras: Dict[int, int] = defaultdict(int)
    act_frames: Dict[int, int] = defaultdict(int)

    label_trials: Dict[str, set] = defaultdict(set)
    label_cameras: Dict[str, int] = defaultdict(int)
    label_frames: Dict[str, int] = defaultdict(int)

    split_trials: Dict[str, set] = defaultdict(set)
    split_label_trials: Dict[Tuple[str, str], set] = defaultdict(set)

    for r in rows:
        act_id = r["activity_id"]
        label = r["label"]
        split = r["split"]
        trial_key = (r["subject_id"], act_id, r["trial_id"])

        act_trials[act_id].add(trial_key)
        act_cameras[act_id] += 1
        act_frames[act_id] += r["frame_count"]

        label_trials[label].add(trial_key)
        label_cameras[label] += 1
        label_frames[label] += r["frame_count"]

        split_trials[split].add(trial_key)
        split_label_trials[(split, label)].add(trial_key)

    activities = []
    for act_id in sorted(ACTIVITY_MAP.keys()):
        act_name, label = ACTIVITY_MAP[act_id]
        activities.append({
            "activity_id": act_id,
            "activity_name": act_name,
            "label": label,
            "trials": len(act_trials[act_id]),
            "cameras": act_cameras[act_id],
            "frames": act_frames[act_id],
        })

    labels = {
        lbl: {
            "trials": len(label_trials[lbl]),
            "cameras": label_cameras[lbl],
            "frames": label_frames[lbl],
        }
        for lbl in ("fall", "non_fall")
    }

    splits = {
        sp: {
            "trials": len(split_trials[sp]),
            "fall_trials": len(split_label_trials[(sp, "fall")]),
            "non_fall_trials": len(split_label_trials[(sp, "non_fall")]),
        }
        for sp in ("train", "val", "test")
        if sp in split_trials
    }

    return {
        "dataset_dir": str(dataset_path),
        "total_trials": sum(a["trials"] for a in activities),
        "total_cameras": sum(a["cameras"] for a in activities),
        "total_frames": sum(a["frames"] for a in activities),
        "activities": activities,
        "labels": labels,
        "splits": splits,
    }


def print_dataset_stats(stats: dict) -> None:
    """In bảng thống kê chi tiết ra console."""
    total_trials = stats["total_trials"] or 1
    print(f"\n=== DATASET STATISTICS: {stats['dataset_dir']} ===")
    print(
        f"Total trials: {stats['total_trials']} | "
        f"Total camera sequences: {stats['total_cameras']} | "
        f"Total frames: {stats['total_frames']:,}\n"
    )

    header = f"{'ID':>2}  {'Activity':<20} {'Label':<10} {'Trials':>7} {'Share':>7} {'CamSeq':>7} {'Frames':>10}"
    print(header)
    print("-" * len(header))
    for item in stats["activities"]:
        pct = 100.0 * item["trials"] / total_trials
        print(
            f"{item['activity_id']:>2}  "
            f"{item['activity_name']:<20} "
            f"{item['label']:<10} "
            f"{item['trials']:>7} "
            f"{pct:>6.2f}% "
            f"{item['cameras']:>7} "
            f"{item['frames']:>10,}"
        )

    print("\n--- Fall vs Non-Fall (by trial) ---")
    for lbl in ("fall", "non_fall"):
        info = stats["labels"][lbl]
        pct = 100.0 * info["trials"] / total_trials
        print(
            f"{lbl:<10}: {info['trials']:>4} trials ({pct:5.2f}%) | "
            f"{info['cameras']:>4} cam seqs | {info['frames']:>8,} frames"
        )

    if stats["splits"]:
        print("\n--- By Split (trials) ---")
        for sp, info in stats["splits"].items():
            print(
                f"{sp:<6}: {info['trials']:>4} trials "
                f"(fall: {info['fall_trials']}, non_fall: {info['non_fall_trials']})"
            )
    print()


def plot_dataset_stats(
    stats: dict,
    unit: str = "trial",
    output: Optional[str | Path] = None,
    show: bool = True,
):
    """
    Vẽ 2 biểu đồ cạnh nhau:
    - Trái: Bar chart thống kê số lượng theo từng nhãn activity (`act`).
    - Phải: Pie plot phần trăm nhãn `fall` và `non_fall`.

    Args:
        stats: Dict trả về từ `collect_dataset_stats()`.
        unit: Đơn vị đếm: `'trial'`, `'camera'`, hoặc `'frame'`.
        output: Đường dẫn lưu ảnh PNG (None = không lưu).
        show: Nếu True và `output` là None thì gọi `plt.show()`;
              nếu False (và `output` là None) thì trả về `matplotlib.figure.Figure`.
    """
    unit_key_map = {
        "trial": ("trials", "Trials"),
        "camera": ("cameras", "Camera Sequences"),
        "frame": ("frames", "Frames"),
    }
    if unit not in unit_key_map:
        raise ValueError(f"Unsupported unit '{unit}'. Choose from {list(unit_key_map.keys())}.")
    val_key, unit_label = unit_key_map[unit]

    activities = stats["activities"]
    act_labels = [f"{a['activity_id']}. {a['activity_name']}" for a in activities]
    act_counts = [a[val_key] for a in activities]
    act_groups = [a["label"] for a in activities]

    colors_map = {"fall": "#e74c3c", "non_fall": "#3498db"}
    bar_colors = [colors_map.get(g, "#95a5a6") for g in act_groups]

    fig, (ax_bar, ax_pie) = plt.subplots(
        1, 2,
        figsize=(15, 6),
        gridspec_kw={"width_ratios": [1.65, 1.0]},
    )

    # 1. Bar chart cho từng nhãn activity
    x = range(len(act_labels))
    bars = ax_bar.bar(x, act_counts, color=bar_colors, edgecolor="black", linewidth=0.6)
    ax_bar.set_xticks(list(x))
    ax_bar.set_xticklabels(act_labels, rotation=35, ha="right", fontsize=9)
    ax_bar.set_ylabel(unit_label, fontsize=10)
    ax_bar.set_title(f"Activity Label Distribution ({unit_label})", fontsize=12, fontweight="bold")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
    ax_bar.set_axisbelow(True)

    max_count = max(act_counts) if act_counts else 1
    ax_bar.set_ylim(0, max_count * 1.15)
    for bar, count in zip(bars, act_counts):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_count * 0.015,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors_map["fall"], label="Fall (1-5)"),
        plt.Rectangle((0, 0), 1, 1, color=colors_map["non_fall"], label="Non-Fall (6-11)"),
    ]
    ax_bar.legend(handles=legend_handles, loc="upper right", frameon=True)

    # 2. Pie plot phần trăm fall vs non_fall
    fall_val = stats["labels"]["fall"][val_key]
    non_fall_val = stats["labels"]["non_fall"][val_key]
    pie_vals = [fall_val, non_fall_val]
    pie_labels = ["Fall", "Non-Fall"]
    pie_colors = [colors_map["fall"], colors_map["non_fall"]]
    total_val = sum(pie_vals) or 1

    def _fmt_pct(pct: float) -> str:
        abs_val = int(round(pct / 100.0 * total_val))
        return f"{pct:.1f}%\n({abs_val:,})"

    ax_pie.pie(
        pie_vals,
        labels=pie_labels,
        colors=pie_colors,
        autopct=_fmt_pct,
        startangle=90,
        explode=(0.04, 0.0),
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 10, "fontweight": "bold"},
    )
    ax_pie.set_title(f"Fall vs Non-Fall ({unit_label})", fontsize=12, fontweight="bold")

    fig.suptitle(
        f"UP-Fall Dataset Statistics  |  Total {unit_label}: {total_val:,}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"[SAVED] {output_path}")
        plt.close(fig)
        return None

    if show:
        plt.show()
        plt.close(fig)
        return None

    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Thống kê và visualize số nhãn activity + tỷ lệ fall/non-fall."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DATASET_DIR),
        help="Đường dẫn tới thư mục UP_fall_dataset",
    )
    parser.add_argument(
        "--unit",
        type=str,
        default="trial",
        choices=["trial", "camera", "frame"],
        help="Đơn vị thống kê: trial, camera, hoặc frame",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Đường dẫn lưu biểu đồ PNG (None = hiển thị trực tiếp)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Chỉ in thống kê ra console, không mở cửa sổ biểu đồ",
    )
    args = parser.parse_args()

    stats = collect_dataset_stats(args.dataset)
    print_dataset_stats(stats)

    if not args.no_show or args.output:
        plot_dataset_stats(
            stats,
            unit=args.unit,
            output=args.output,
            show=not args.no_show,
        )


if __name__ == "__main__":
    main()
