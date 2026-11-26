"""
training/evaluate.py

Evaluation Pipeline & Temporal Attention Analysis for the 4 BiLSTM Combos
on the UP-Fall Test Split (Subjects 16-17).

Usage (from repository root):
    python training/evaluate.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.Config import (  # noqa: E402
    CHECKPOINT_BILSTM_DIR,
    CLASSES,
    EVAL_STRIDE,
    FALL_CLASS_IDX,
    KEYPOINTS_DIR,
    NUM_CLASSES,
    TARGET_FPS,
    TRAIN_CONFIG,
    WINDOW_SIZE,
)
from models.BiLSTM.bilstm import load_checkpoint  # noqa: E402
from preprocessing.feature_engineering import extract_features, find_fall_motion_peak  # noqa: E402
from preprocessing.har_dataset import HARDataset  # noqa: E402
from training.metrics import (  # noqa: E402
    compute_classification_metrics,
    compute_confusion_matrix,
    compute_per_class_metrics,
)
from training.plotting import (  # noqa: E402
    plot_confusion_matrices_grid,
    plot_confusion_matrix,
    plot_fall_metrics_comparison,
    plot_macro_f1_comparison,
    plot_temporal_attention_fall_peak,
)
from training.utils import (  # noqa: E402
    COMBO_SPECS,
    count_parameters,
    extract_sample_identities,
    get_checkpoint_path,
    get_combo_display_name,
    get_combo_name,
    get_evaluation_output_dir,
    get_expected_input_dim,
    resolve_device,
    save_json,
    verify_sample_alignment,
)


def evaluate_checkpoint(
    checkpoint_path: Path,
    expected_model_type: Optional[str] = None,
    expected_use_fe: Optional[bool] = None,
    batch_size: int = TRAIN_CONFIG["batch_size"],
    device_arg: str = "auto",
    num_workers: int = 0,
    keypoints_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Load a trained checkpoint via load_checkpoint(), run inference on Test split
    (Subjects 16-17) using argmax (no demo threshold), and return metrics,
    per-class breakdown, confusion matrices, and traceable prediction DataFrame.
    """
    checkpoint_path = Path(checkpoint_path)
    device = resolve_device(device_arg)

    model, meta = load_checkpoint(checkpoint_path, device=str(device))
    model.eval()

    model_type = str(meta["model_type"])
    use_fe = bool(meta["use_fe"])
    input_dim = int(meta["input_dim"])
    window_size = int(meta.get("window_size", WINDOW_SIZE))
    meta_classes = list(meta.get("classes", CLASSES))

    if expected_model_type is not None and model_type != expected_model_type:
        raise ValueError(f"Checkpoint model_type={model_type!r} != expected {expected_model_type!r}")
    if expected_use_fe is not None and use_fe != expected_use_fe:
        raise ValueError(f"Checkpoint use_fe={use_fe!r} != expected {expected_use_fe!r}")

    expected_dim = get_expected_input_dim(model_type, use_fe)
    if input_dim != expected_dim:
        raise ValueError(f"Checkpoint input_dim={input_dim} != Config expected {expected_dim}")
    if meta_classes != CLASSES:
        raise ValueError(f"Checkpoint class order {meta_classes} != Config CLASSES {CLASSES}")

    test_dataset = HARDataset(
        split="test",
        model_type=model_type,
        use_fe=use_fe,
        window_size=window_size,
        keypoints_dir=keypoints_dir,
        augment=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    identities = extract_sample_identities(test_dataset)

    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    with torch.inference_mode():
        for x, y, mask in test_loader:
            x = x.to(device)
            mask = mask.to(device)
            logits, _ = model(x, mask=mask)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=-1)

            all_probs.append(probs)
            all_preds.append(preds)
            all_targets.append(y.numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    probs_arr = np.concatenate(all_probs, axis=0)

    assert len(y_true) == len(identities), "Prediction count does not match dataset sample count."

    metrics = compute_classification_metrics(y_true, y_pred)
    per_class_df = compute_per_class_metrics(y_true, y_pred)
    cm_counts = compute_confusion_matrix(y_true, y_pred, normalize=None)
    cm_norm = compute_confusion_matrix(y_true, y_pred, normalize="true")

    # Build traceable predictions table
    pred_rows: List[Dict[str, Any]] = []
    for idx, ident in enumerate(identities):
        row: Dict[str, Any] = {
            "sample_idx": idx,
            "trial_key": ident["trial_key"],
            "start_frame": ident["start_frame"],
            "end_frame": ident["end_frame"],
            "pad_needed": ident["pad_needed"],
            "y_true": int(y_true[idx]),
            "true_class": CLASSES[int(y_true[idx])],
            "y_pred": int(y_pred[idx]),
            "pred_class": CLASSES[int(y_pred[idx])],
            "correct": bool(y_true[idx] == y_pred[idx]),
        }
        for c_idx, c_name in enumerate(CLASSES):
            row[f"prob_{c_name}"] = float(probs_arr[idx, c_idx])
        pred_rows.append(row)

    predictions_df = pd.DataFrame(pred_rows)
    combo_name = get_combo_name(model_type, use_fe)

    return {
        "combo_name": combo_name,
        "display_name": get_combo_display_name(model_type, use_fe),
        "model_type": model_type,
        "use_fe": use_fe,
        "input_dim": input_dim,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": int(meta.get("epoch", -1)),
        "checkpoint_val_macro_f1": float(meta.get("val_macro_f1", float("nan"))),
        "param_counts": count_parameters(model),
        "num_test_samples": int(len(y_true)),
        "metrics": metrics,
        "per_class_df": per_class_df,
        "cm_counts": cm_counts,
        "cm_norm": cm_norm,
        "identities": identities,
        "predictions_df": predictions_df,
    }


def select_deterministic_test_fall_trial(
    keypoints_dir: Optional[Path] = None,
    min_fused_valid_ratio: float = 0.90,
) -> Dict[str, Any]:
    """
    Pre-specified, reproducible selection criterion for a Test Fall trial
    (chosen purely from metadata BEFORE inspecting any predictions/attention):
    - split == 'test' (Subjects 16-17)
    - class_name == 'fall'
    - fused_valid_ratio >= min_fused_valid_ratio in BOTH YOLO and MediaPipe metadata
    - sort ascending by trial_key and pick the first trial.
    """
    base_dir = Path(keypoints_dir) if keypoints_dir is not None else KEYPOINTS_DIR
    df_yolo = pd.read_csv(base_dir / "yolo" / "metadata_all.csv")
    df_mp = pd.read_csv(base_dir / "mediapipe" / "metadata_all.csv")

    y_fall = df_yolo[(df_yolo["split"] == "test") & (df_yolo["class_name"] == "fall")]
    m_fall = df_mp[(df_mp["split"] == "test") & (df_mp["class_name"] == "fall")]

    merged = y_fall.merge(
        m_fall[["trial_key", "fused_valid_ratio"]],
        on="trial_key",
        suffixes=("_yolo", "_mediapipe"),
    )
    qualified = merged[
        (merged["fused_valid_ratio_yolo"] >= min_fused_valid_ratio)
        & (merged["fused_valid_ratio_mediapipe"] >= min_fused_valid_ratio)
    ].sort_values("trial_key", ascending=True)

    if qualified.empty:
        # Fallback: highest combined fused_valid_ratio, deterministic tie-break on trial_key
        merged["combined_ratio"] = merged["fused_valid_ratio_yolo"] + merged["fused_valid_ratio_mediapipe"]
        qualified = merged.sort_values(["combined_ratio", "trial_key"], ascending=[False, True])

    chosen = qualified.iloc[0]
    return {
        "trial_key": str(chosen["trial_key"]),
        "subject_id": int(chosen["subject_id"]),
        "activity_id": int(chosen["activity_id"]),
        "activity_name": str(chosen["activity_name"]),
        "n_frames": int(chosen["n_frames"]),
        "fused_valid_ratio_yolo": float(chosen["fused_valid_ratio_yolo"]),
        "fused_valid_ratio_mediapipe": float(chosen["fused_valid_ratio_mediapipe"]),
        "selection_criterion": (
            f"First test-split fall trial (alphabetical by trial_key) with "
            f"fused_valid_ratio >= {min_fused_valid_ratio:.2f} on both YOLO and MediaPipe metadata."
        ),
    }


def _compute_smoothed_motion_energy(features: np.ndarray, model_type: str, smooth_win: int = 5) -> np.ndarray:
    """Compute the exact smoothed joint speed curve used by find_fall_motion_peak()."""
    T = features.shape[0]
    n_kp_total = 34 if model_type == "yolo" else 66
    dx_dy = features[:, : n_kp_total * 5].reshape(T, n_kp_total, 5)[:, :, 2:4]
    speeds = np.linalg.norm(dx_dy, axis=-1).mean(axis=-1)
    if T >= smooth_win:
        kernel = np.ones(smooth_win, dtype=np.float32) / float(smooth_win)
        speeds = np.convolve(speeds, kernel, mode="same")
    return speeds


def analyze_temporal_attention(
    checkpoint_path: Path,
    trial_key: Optional[str] = None,
    device_arg: str = "auto",
    keypoints_dir: Optional[Path] = None,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Run Temporal Attention analysis on a Test Fall trial using an FE checkpoint:
    1. Load raw keypoints for the trial.
    2. Compute extract_features(..., use_fe=True) over the full trial.
    3. Compute find_fall_motion_peak().
    4. Select the test sliding window (EVAL_STRIDE=9, WINDOW_SIZE=36) containing
       motion_peak whose center is closest to motion_peak.
    5. Run model(x, mask=mask) to extract attn_weights.
    6. Map local indices to global trial frames and compute peak alignment offset.
    7. Optionally render attention_fall_peak.png.
    """
    base_dir = Path(keypoints_dir) if keypoints_dir is not None else KEYPOINTS_DIR
    device = resolve_device(device_arg)

    model, meta = load_checkpoint(Path(checkpoint_path), device=str(device))
    model.eval()

    model_type = str(meta["model_type"])
    use_fe = bool(meta["use_fe"])
    if not use_fe:
        raise ValueError("Temporal Attention fall-peak analysis requires an FE checkpoint (use_fe=True).")

    window_size = int(meta.get("window_size", WINDOW_SIZE))

    # Select trial deterministically if not specified
    if trial_key is None:
        trial_selection = select_deterministic_test_fall_trial(keypoints_dir=base_dir)
        trial_key = trial_selection["trial_key"]
        criterion = trial_selection["selection_criterion"]
    else:
        criterion = f"Explicitly provided test fall trial_key={trial_key!r}."

    meta_df = pd.read_csv(base_dir / model_type / "metadata_all.csv")
    row_df = meta_df[(meta_df["split"] == "test") & (meta_df["trial_key"] == trial_key)]
    if row_df.empty:
        raise ValueError(f"Trial {trial_key!r} not found in test split for model_type={model_type!r}.")
    row = row_df.iloc[0]

    # 1. Load raw keypoints
    raw_kp = np.load(base_dir / str(row["npy_rel_path"]))
    # 2. Full-trial Feature Engineering
    trial_feats = extract_features(raw_kp, model_type=model_type, use_fe=True)
    n_frames = int(trial_feats.shape[0])

    # 3. Motion peak heuristic
    motion_peak = int(find_fall_motion_peak(trial_feats, model_type=model_type))
    motion_energy = _compute_smoothed_motion_energy(trial_feats, model_type=model_type)

    # 4. Select Test window (EVAL_STRIDE) containing motion_peak closest to center
    candidate_starts = list(range(0, max(1, n_frames - window_size + 1), EVAL_STRIDE))
    containing = [s for s in candidate_starts if s <= motion_peak < s + window_size]
    if not containing:
        containing = candidate_starts

    window_start = min(containing, key=lambda s: (abs((s + window_size / 2.0) - motion_peak), s))
    window_end = min(window_start + window_size, n_frames)
    window_feats = trial_feats[window_start:window_end].copy()

    pad_needed = max(0, window_size - window_feats.shape[0])
    valid_mask = np.ones(window_size, dtype=bool)
    if pad_needed > 0:
        pad_arr = np.zeros((pad_needed, window_feats.shape[1]), dtype=np.float32)
        window_feats = np.concatenate([window_feats, pad_arr], axis=0)
        valid_mask[window_size - pad_needed :] = False

    # 5-6. Forward pass with mask to get attn_weights
    x_tensor = torch.from_numpy(window_feats).unsqueeze(0).float().to(device)
    mask_tensor = torch.from_numpy(valid_mask).unsqueeze(0).bool().to(device)
    with torch.inference_mode():
        logits, attn = model(x_tensor, mask=mask_tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        attn_weights = attn.squeeze(0).cpu().numpy()

    valid_len = window_size - pad_needed
    attn_valid = attn_weights[:valid_len]
    attn_peak_local = int(np.argmax(attn_valid))
    attn_peak_global = int(window_start + attn_peak_local)

    offset_frames = int(attn_peak_global - motion_peak)
    abs_offset_frames = abs(offset_frames)
    offset_sec = float(offset_frames / float(TARGET_FPS))
    abs_offset_sec = float(abs_offset_frames / float(TARGET_FPS))

    pred_idx = int(np.argmax(probs))
    pred_class = CLASSES[pred_idx]

    result = {
        "trial_key": str(trial_key),
        "subject_id": int(row["subject_id"]),
        "activity_id": int(row["activity_id"]),
        "activity_name": str(row["activity_name"]),
        "model_type": model_type,
        "display_name": get_combo_display_name(model_type, True),
        "selection_criterion": criterion,
        "n_frames": n_frames,
        "window_start": int(window_start),
        "window_end": int(window_end),
        "pad_needed": int(pad_needed),
        "motion_peak_frame": int(motion_peak),
        "attn_peak_local_idx": int(attn_peak_local),
        "attn_peak_global_frame": int(attn_peak_global),
        "attn_peak_weight": float(attn_valid[attn_peak_local]),
        "offset_frames": int(offset_frames),
        "abs_offset_frames": int(abs_offset_frames),
        "offset_sec": offset_sec,
        "abs_offset_sec": abs_offset_sec,
        "fps": int(TARGET_FPS),
        "pred_class": pred_class,
        "fall_prob": float(probs[FALL_CLASS_IDX]),
        "class_probs": {CLASSES[i]: float(probs[i]) for i in range(NUM_CLASSES)},
        "disclaimer": (
            "find_fall_motion_peak() is a kinematic velocity heuristic, not a ground-truth impact "
            "timestamp. Temporal attention weights provide descriptive evidence, not causal proof."
        ),
    }

    if save_path is not None:
        window_global_frames = np.arange(window_start, window_start + valid_len)
        global_trial_frames = np.arange(n_frames)
        plot_temporal_attention_fall_peak(
            global_trial_frames=global_trial_frames,
            motion_energy=motion_energy,
            window_global_frames=window_global_frames,
            attn_weights=attn_valid,
            motion_peak_frame=motion_peak,
            attn_peak_frame=attn_peak_global,
            window_start=window_start,
            window_end=window_start + valid_len,
            trial_info=result,
            save_path=Path(save_path),
            fps=TARGET_FPS,
            dpi=300,
        )
        result["figure_path"] = str(save_path)

    return result


def evaluate_all_combos(
    checkpoint_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    batch_size: int = TRAIN_CONFIG["batch_size"],
    device_arg: str = "auto",
    num_workers: int = 0,
    keypoints_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate all 4 official BiLSTM checkpoints on Test split (Subjects 16-17),
    verify sample alignment, export CSVs, prediction files, figures, and run
    Temporal Attention fall-peak analysis.
    """
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else CHECKPOINT_BILSTM_DIR
    out_dir = Path(output_dir) if output_dir is not None else get_evaluation_output_dir()
    preds_dir = out_dir / "predictions"
    figs_dir = out_dir / "figures"
    preds_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify all 4 official checkpoints exist before starting
    missing_ckpts = []
    for spec in COMBO_SPECS:
        p = get_checkpoint_path(spec["model_type"], spec["use_fe"], checkpoint_dir=ckpt_dir)
        if not p.exists():
            missing_ckpts.append(str(p))
    if missing_ckpts:
        raise FileNotFoundError(
            "Missing official checkpoint(s) required for 4-combo evaluation:\n  - "
            + "\n  - ".join(missing_ckpts)
        )

    # 2. Evaluate each combo
    results_by_combo: Dict[str, Dict[str, Any]] = {}
    identities_by_combo: Dict[str, List[Dict[str, Any]]] = {}
    comparison_rows: List[Dict[str, Any]] = []
    per_class_tables: List[pd.DataFrame] = []

    for spec in COMBO_SPECS:
        combo_name = spec["combo_name"]
        ckpt_path = get_checkpoint_path(spec["model_type"], spec["use_fe"], checkpoint_dir=ckpt_dir)
        if verbose:
            print(f"[EVAL] Evaluating {spec['display_name']} from {ckpt_path.name} ...")

        res = evaluate_checkpoint(
            checkpoint_path=ckpt_path,
            expected_model_type=spec["model_type"],
            expected_use_fe=spec["use_fe"],
            batch_size=batch_size,
            device_arg=device_arg,
            num_workers=num_workers,
            keypoints_dir=keypoints_dir,
        )
        results_by_combo[combo_name] = res
        identities_by_combo[combo_name] = res["identities"]

        # Save traceable predictions CSV
        pred_csv_path = preds_dir / f"{combo_name}_test_predictions.csv"
        res["predictions_df"].to_csv(pred_csv_path, index=False)

        # Save individual counts & normalized confusion matrices
        plot_confusion_matrix(
            cm=res["cm_counts"],
            title=f"Confusion Matrix (Counts) — {res['display_name']}",
            save_path=figs_dir / f"cm_{combo_name}_counts.png",
            normalized=False,
        )
        plot_confusion_matrix(
            cm=res["cm_norm"],
            title=f"Confusion Matrix (Normalized) — {res['display_name']}",
            save_path=figs_dir / f"cm_{combo_name}_normalized.png",
            normalized=True,
        )

        m = res["metrics"]
        comparison_rows.append(
            {
                "combo_id": spec["combo_id"],
                "combo_name": combo_name,
                "display_name": res["display_name"],
                "model_type": res["model_type"],
                "use_fe": res["use_fe"],
                "input_dim": res["input_dim"],
                "num_params": res["param_counts"]["total"],
                "best_epoch": res["checkpoint_epoch"],
                "val_macro_f1_pct": round(res["checkpoint_val_macro_f1"] * 100.0, 4),
                "overall_accuracy_pct": round(m["overall_accuracy"] * 100.0, 4),
                "macro_precision_pct": round(m["macro_precision"] * 100.0, 4),
                "macro_recall_pct": round(m["macro_recall"] * 100.0, 4),
                "macro_f1_pct": round(m["macro_f1"] * 100.0, 4),
                "fall_precision_pct": round(m["fall_precision"] * 100.0, 4),
                "fall_recall_pct": round(m["fall_recall"] * 100.0, 4),
                "fall_f1_pct": round(m["fall_f1"] * 100.0, 4),
                "num_test_samples": res["num_test_samples"],
            }
        )

        pc_df = res["per_class_df"].copy()
        pc_df.insert(0, "combo_name", combo_name)
        pc_df.insert(1, "display_name", res["display_name"])
        per_class_tables.append(pc_df)

        if verbose:
            print(
                f"       Acc={m['overall_accuracy']*100:.2f}% | Macro F1={m['macro_f1']*100:.2f}% "
                f"| Fall P/R/F1={m['fall_precision']*100:.2f}%/{m['fall_recall']*100:.2f}%/{m['fall_f1']*100:.2f}%"
            )

    # 3. Verify sample alignment across all 4 combos
    aligned, alignment_report = verify_sample_alignment(identities_by_combo)
    if not aligned:
        raise RuntimeError(f"Test sample alignment mismatch across combos: {alignment_report}")

    # 4. Export comparison & per-class metrics CSVs
    metrics_comparison_df = pd.DataFrame(comparison_rows)
    per_class_all_df = pd.concat(per_class_tables, ignore_index=True)

    metrics_comparison_df.to_csv(out_dir / "metrics_comparison.csv", index=False)
    per_class_all_df.to_csv(out_dir / "per_class_metrics.csv", index=False)

    # 5. Combined 2x2 Confusion Matrix + Comparison Bar Charts
    combo_order = [spec["combo_name"] for spec in COMBO_SPECS]
    cms_norm = {k: results_by_combo[k]["cm_norm"] for k in combo_order}
    titles = {k: results_by_combo[k]["display_name"] for k in combo_order}

    plot_confusion_matrices_grid(
        cms_by_combo=cms_norm,
        titles_by_combo=titles,
        combo_order=combo_order,
        save_path=figs_dir / "confusion_matrices_2x2.png",
        normalized=True,
    )
    plot_macro_f1_comparison(
        metrics_df=metrics_comparison_df,
        save_path=figs_dir / "macro_f1_comparison.png",
    )
    plot_fall_metrics_comparison(
        metrics_df=metrics_comparison_df,
        save_path=figs_dir / "fall_metrics_comparison.png",
    )

    # 6. Temporal Attention Analysis on deterministic Test Fall trial
    selected_trial = select_deterministic_test_fall_trial(keypoints_dir=keypoints_dir)
    yolo_fe_ckpt = get_checkpoint_path("yolo", True, checkpoint_dir=ckpt_dir)
    mp_fe_ckpt = get_checkpoint_path("mediapipe", True, checkpoint_dir=ckpt_dir)

    attn_yolo = analyze_temporal_attention(
        checkpoint_path=yolo_fe_ckpt,
        trial_key=selected_trial["trial_key"],
        device_arg=device_arg,
        keypoints_dir=keypoints_dir,
        save_path=figs_dir / "attention_fall_peak.png",
    )
    attn_mp = analyze_temporal_attention(
        checkpoint_path=mp_fe_ckpt,
        trial_key=selected_trial["trial_key"],
        device_arg=device_arg,
        keypoints_dir=keypoints_dir,
        save_path=figs_dir / "attention_fall_peak_mediapipe.png",
    )

    # 7. Save structured evaluation summary JSON
    summary = {
        "alignment": alignment_report,
        "metrics_comparison": comparison_rows,
        "confusion_matrices_counts": {
            k: results_by_combo[k]["cm_counts"].tolist() for k in combo_order
        },
        "confusion_matrices_normalized": {
            k: np.round(results_by_combo[k]["cm_norm"], 6).tolist() for k in combo_order
        },
        "temporal_attention": {
            "selected_trial": selected_trial,
            "yolo_fe": attn_yolo,
            "mediapipe_fe": attn_mp,
        },
    }
    save_json(summary, out_dir / "evaluation_summary.json")

    if verbose:
        print(f"\n[EVAL DONE] Saved comparison tables, predictions, and figures to: {out_dir}")
        print(
            f"  Attention Alignment ({selected_trial['trial_key']}): "
            f"YOLO FE offset={attn_yolo['offset_frames']:+d} frames ({attn_yolo['abs_offset_sec']:.3f}s) | "
            f"MediaPipe FE offset={attn_mp['offset_frames']:+d} frames ({attn_mp['abs_offset_sec']:.3f}s)"
        )

    return {
        "metrics_comparison_df": metrics_comparison_df,
        "per_class_df": per_class_all_df,
        "results_by_combo": results_by_combo,
        "alignment": alignment_report,
        "temporal_attention": {"yolo_fe": attn_yolo, "mediapipe_fe": attn_mp},
        "output_dir": out_dir,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate all 4 official BiLSTM checkpoints on the UP-Fall Test set."
    )
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=TRAIN_CONFIG["batch_size"])
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num_workers", type=int, default=0)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    evaluate_all_combos(
        checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        batch_size=args.batch_size,
        device_arg=args.device,
        num_workers=args.num_workers,
        verbose=True,
    )


if __name__ == "__main__":
    main()
