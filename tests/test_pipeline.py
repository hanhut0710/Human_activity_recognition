"""
tests/test_pipeline.py

Comprehensive test suite for Section 2 (Training, Evaluation, Metrics,
Data Integrity, Checkpoint Round-Trip, and CLI Validation).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.Config import (  # noqa: E402
    ACTIVITY_MAP,
    CLASSES,
    CLASS_TO_IDX,
    FEATURE_DIMS,
    KEYPOINTS_DIR,
    NUM_CLASSES,
    RAW_FEATURE_DIMS,
    SPLIT_SUBJECTS,
    WINDOW_SIZE,
)
from models.BiLSTM.bilstm import build_model, load_checkpoint, save_checkpoint  # noqa: E402
from preprocessing.har_dataset import HARDataset  # noqa: E402
from training.evaluate import (  # noqa: E402
    build_arg_parser as build_eval_arg_parser,
    evaluate_all_combos,
)
from training.metrics import (  # noqa: E402
    compute_classification_metrics,
    compute_confusion_matrix,
    compute_epoch_metrics,
    compute_per_class_metrics,
)
from training.train import (  # noqa: E402
    build_arg_parser as build_train_arg_parser,
    train_model,
)
from training.utils import (  # noqa: E402
    COMBO_SPECS,
    compute_class_weights,
    extract_sample_identities,
    get_checkpoint_path,
    get_training_output_dir,
    set_seed,
    to_json_safe,
    verify_sample_alignment,
)

COMBO_PARAMS = [
    ("yolo", False, 102),
    ("yolo", True, 178),
    ("mediapipe", False, 198),
    ("mediapipe", True, 338),
]


def test_class_mapping_and_order():
    expected_classes = [
        "fall",
        "walking",
        "standing",
        "sitting",
        "picking_up",
        "jumping",
        "lying",
    ]
    assert CLASSES == expected_classes
    assert NUM_CLASSES == 7
    assert CLASS_TO_IDX == {c: i for i, c in enumerate(expected_classes)}
    for act_id in range(1, 6):
        assert ACTIVITY_MAP[act_id] == "fall"
    assert ACTIVITY_MAP[6] == "walking"
    assert ACTIVITY_MAP[7] == "standing"
    assert ACTIVITY_MAP[8] == "sitting"
    assert ACTIVITY_MAP[9] == "picking_up"
    assert ACTIVITY_MAP[10] == "jumping"
    assert ACTIVITY_MAP[11] == "lying"


@pytest.mark.parametrize("model_type", ["yolo", "mediapipe"])
def test_subject_leakage_and_split_integrity(model_type: str):
    meta_csv = KEYPOINTS_DIR / model_type / "metadata_all.csv"
    assert meta_csv.exists()
    df = pd.read_csv(meta_csv)

    assert len(df) == 541
    assert df["trial_key"].nunique() == 541
    assert df["split"].value_counts().to_dict() == {"train": 378, "valid": 97, "test": 66}

    train_subs = set(df[df["split"] == "train"]["subject_id"].unique())
    valid_subs = set(df[df["split"] == "valid"]["subject_id"].unique())
    test_subs = set(df[df["split"] == "test"]["subject_id"].unique())

    assert sorted(train_subs) == SPLIT_SUBJECTS["train"]
    assert sorted(valid_subs) == SPLIT_SUBJECTS["valid"]
    assert sorted(test_subs) == SPLIT_SUBJECTS["test"]
    assert train_subs.isdisjoint(valid_subs)
    assert train_subs.isdisjoint(test_subs)
    assert valid_subs.isdisjoint(test_subs)


@pytest.mark.parametrize("model_type,use_fe,expected_dim", COMBO_PARAMS)
def test_input_shape_and_forward_backward_pass(model_type: str, use_fe: bool, expected_dim: int):
    ds = HARDataset(split="test", model_type=model_type, use_fe=use_fe, augment=False)
    x0, y0, m0 = ds[0]
    assert x0.shape == (WINDOW_SIZE, expected_dim)
    assert x0.dtype == torch.float32
    assert y0.dtype == torch.int64
    assert m0.shape == (WINDOW_SIZE,)
    assert m0.dtype == torch.bool

    set_seed(42)
    model = build_model(model_type=model_type, use_fe=use_fe)
    bx = torch.stack([ds[i][0] for i in range(4)], dim=0)
    by = torch.stack([ds[i][1] for i in range(4)], dim=0)
    bm = torch.stack([ds[i][2] for i in range(4)], dim=0)

    logits, attn = model(bx, mask=bm)
    assert logits.shape == (4, NUM_CLASSES)
    assert attn is not None and attn.shape == (4, WINDOW_SIZE)

    loss = nn.CrossEntropyLoss(label_smoothing=0.05)(logits, by)
    assert torch.isfinite(loss).item()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all().item() for g in grads)


@pytest.mark.parametrize("model_type,use_fe,expected_dim", COMBO_PARAMS)
def test_padding_mask_zeros_out_padded_attention(model_type: str, use_fe: bool, expected_dim: int):
    set_seed(123)
    model = build_model(model_type=model_type, use_fe=use_fe)
    model.eval()

    x = torch.randn(3, WINDOW_SIZE, expected_dim)
    mask = torch.ones(3, WINDOW_SIZE, dtype=torch.bool)
    mask[:, 24:] = False

    with torch.inference_mode():
        logits, attn = model(x, mask=mask)

    assert logits.shape == (3, NUM_CLASSES)
    assert attn is not None and attn.shape == (3, WINDOW_SIZE)
    assert torch.allclose(attn[:, 24:], torch.zeros_like(attn[:, 24:]), atol=1e-6)
    assert torch.allclose(attn[:, :24].sum(dim=-1), torch.ones(3), atol=1e-5)


def test_metrics_with_known_labels():
    # Perfect prediction on 7 classes
    y_true = np.array([0, 0, 1, 2, 3, 4, 5, 6])
    y_pred = np.array([0, 0, 1, 2, 3, 4, 5, 6])
    m = compute_classification_metrics(y_true, y_pred)
    assert m["overall_accuracy"] == pytest.approx(1.0)
    assert m["macro_precision"] == pytest.approx(1.0)
    assert m["macro_recall"] == pytest.approx(1.0)
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["fall_precision"] == pytest.approx(1.0)
    assert m["fall_recall"] == pytest.approx(1.0)
    assert m["fall_f1"] == pytest.approx(1.0)

    # Known partial errors: 2 fall samples (1 TP, 1 FN predicted as lying), 1 FP from lying
    y_true2 = np.array([0, 0, 1, 2, 3, 4, 5, 6, 6])
    y_pred2 = np.array([0, 6, 1, 2, 3, 4, 5, 0, 6])
    m2 = compute_classification_metrics(y_true2, y_pred2)
    assert m2["overall_accuracy"] == pytest.approx(7 / 9)
    assert m2["fall_precision"] == pytest.approx(0.5)
    assert m2["fall_recall"] == pytest.approx(0.5)
    assert m2["fall_f1"] == pytest.approx(0.5)

    pc = compute_per_class_metrics(y_true2, y_pred2)
    assert list(pc["class_name"]) == CLASSES
    assert list(pc["support"]) == [2, 1, 1, 1, 1, 1, 2]

    # Missing classes should respect zero_division=0 with fixed 7 labels
    em = compute_epoch_metrics([0, 1], [0, 1])
    assert em["accuracy"] == pytest.approx(1.0)
    assert em["macro_f1"] == pytest.approx(2.0 / 7.0)


def test_confusion_matrix_shapes_and_normalization():
    y_true = np.array([0, 0, 1, 2, 3, 4, 5, 6])
    y_pred = np.array([0, 6, 1, 2, 3, 4, 5, 6])
    cm_counts = compute_confusion_matrix(y_true, y_pred, normalize=None)
    cm_norm = compute_confusion_matrix(y_true, y_pred, normalize="true")

    assert cm_counts.shape == (7, 7)
    assert cm_norm.shape == (7, 7)
    assert cm_counts[0, 0] == 1 and cm_counts[0, 6] == 1
    assert cm_norm[0, 0] == pytest.approx(0.5)
    assert cm_norm[0, 6] == pytest.approx(0.5)
    assert np.allclose(cm_norm.sum(axis=1), np.ones(7))


@pytest.mark.parametrize("model_type,use_fe,expected_dim", COMBO_PARAMS)
def test_checkpoint_roundtrip(tmp_path: Path, model_type: str, use_fe: bool, expected_dim: int):
    set_seed(42)
    model = build_model(model_type=model_type, use_fe=use_fe)
    model.eval()
    ckpt_path = tmp_path / f"test_{model_type}_{int(use_fe)}.pt"

    extra = to_json_safe(
        {
            "epoch": 7,
            "val_macro_f1": 0.8765,
            "seed": 42,
            "training_hyperparameters": {"lr": 1e-3, "weight_decay": 1e-4},
        }
    )
    save_checkpoint(
        model=model,
        path=ckpt_path,
        model_type=model_type,
        use_fe=use_fe,
        window_size=WINDOW_SIZE,
        extra_meta=extra,
    )
    loaded, meta = load_checkpoint(ckpt_path, device="cpu")
    assert meta["model_type"] == model_type
    assert bool(meta["use_fe"]) is use_fe
    assert int(meta["input_dim"]) == expected_dim
    assert int(meta["epoch"]) == 7
    assert meta["classes"] == CLASSES

    x = torch.randn(2, WINDOW_SIZE, expected_dim)
    mask = torch.ones(2, WINDOW_SIZE, dtype=torch.bool)
    with torch.inference_mode():
        out1, attn1 = model(x, mask=mask)
        out2, attn2 = loaded(x, mask=mask)
    assert torch.allclose(out1, out2, atol=1e-6)
    assert torch.allclose(attn1, attn2, atol=1e-6)


def test_test_sample_alignment_across_4_combos():
    identities_by_combo = {}
    for spec in COMBO_SPECS:
        ds = HARDataset(split="test", model_type=spec["model_type"], use_fe=spec["use_fe"], augment=False)
        identities_by_combo[spec["combo_name"]] = extract_sample_identities(ds)

    aligned, report = verify_sample_alignment(identities_by_combo)
    assert aligned is True
    assert len(set(report["counts"].values())) == 1
    assert report["counts"]["yolo_no_fe"] == 3501


def test_output_file_isolation_and_class_weights():
    out_dirs = [get_training_output_dir(s["model_type"], s["use_fe"]) for s in COMBO_SPECS]
    ckpt_paths = [get_checkpoint_path(s["model_type"], s["use_fe"]) for s in COMBO_SPECS]
    assert len(set(out_dirs)) == 4
    assert len(set(ckpt_paths)) == 4

    train_ds = HARDataset(split="train", model_type="yolo", use_fe=True, augment=False)
    weights = compute_class_weights(train_ds)
    assert weights.shape == (NUM_CLASSES,)
    assert torch.isfinite(weights).all().item()
    assert (weights > 0).all().item()

    val_ds = HARDataset(split="valid", model_type="yolo", use_fe=True, augment=False)
    with pytest.raises(ValueError):
        compute_class_weights(val_ds)


def test_reproducibility_of_model_init():
    set_seed(42)
    m1 = build_model("yolo", use_fe=True)
    set_seed(42)
    m2 = build_model("yolo", use_fe=True)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)


def test_cli_argument_validation():
    train_parser = build_train_arg_parser()
    args = train_parser.parse_args(
        ["--model_type", "yolo", "--use_fe", "1", "--class_weights", "0", "--amp", "0", "--smoke_test"]
    )
    assert args.model_type == "yolo"
    assert args.use_fe is True
    assert args.class_weights is False
    assert args.amp is False
    assert args.smoke_test is True

    with pytest.raises(SystemExit):
        train_parser.parse_args(["--model_type", "invalid", "--use_fe", "1"])

    eval_parser = build_eval_arg_parser()
    eval_args = eval_parser.parse_args(["--device", "cpu", "--batch_size", "32"])
    assert eval_args.device == "cpu"
    assert eval_args.batch_size == 32


def test_train_cli_smoke_test_isolated(tmp_path: Path):
    out_dir = tmp_path / "smoke_yolo_fe"
    ckpt_path = out_dir / "smoke.pt"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "training" / "train.py"),
        "--model_type",
        "yolo",
        "--use_fe",
        "1",
        "--epochs",
        "1",
        "--device",
        "cpu",
        "--smoke_test",
        "--output_dir",
        str(out_dir),
        "--checkpoint_path",
        str(ckpt_path),
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert ckpt_path.exists()
    assert (out_dir / "history.csv").exists()
    assert (out_dir / "run_config.json").exists()
    assert (out_dir / "training_summary.json").exists()
    assert (out_dir / "learning_curves.png").exists()


def test_evaluate_pipeline_end_to_end_isolated(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpts"
    eval_out = tmp_path / "eval_out"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Create 4 tiny dummy checkpoints in tmp_path (never touching official checkpoints)
    set_seed(42)
    for spec in COMBO_SPECS:
        m = build_model(spec["model_type"], use_fe=spec["use_fe"])
        save_checkpoint(
            model=m,
            path=ckpt_dir / spec["checkpoint_name"],
            model_type=spec["model_type"],
            use_fe=spec["use_fe"],
            window_size=WINDOW_SIZE,
            extra_meta={"epoch": 1, "val_macro_f1": 0.5, "seed": 42},
        )

    cmd = [
        sys.executable,
        str(REPO_ROOT / "training" / "evaluate.py"),
        "--checkpoint_dir",
        str(ckpt_dir),
        "--output_dir",
        str(eval_out),
        "--device",
        "cpu",
        "--batch_size",
        "128",
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Eval CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    assert (eval_out / "metrics_comparison.csv").exists()
    assert (eval_out / "per_class_metrics.csv").exists()
    assert (eval_out / "evaluation_summary.json").exists()
    assert (eval_out / "figures" / "confusion_matrices_2x2.png").exists()
    assert (eval_out / "figures" / "macro_f1_comparison.png").exists()
    assert (eval_out / "figures" / "fall_metrics_comparison.png").exists()
    assert (eval_out / "figures" / "attention_fall_peak.png").exists()
    for spec in COMBO_SPECS:
        cname = spec["combo_name"]
        assert (eval_out / "predictions" / f"{cname}_test_predictions.csv").exists()
        assert (eval_out / "figures" / f"cm_{cname}_counts.png").exists()
        assert (eval_out / "figures" / f"cm_{cname}_normalized.png").exists()
