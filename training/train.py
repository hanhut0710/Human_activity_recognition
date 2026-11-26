"""
training/train.py

Training pipeline for 4-Combo BiLSTM + Temporal Attention experiments
on UP-Fall Dataset (YOLO/MediaPipe x Without FE/With FE).

Usage (from repository root):
    python training/train.py --model_type yolo --use_fe 0
    python training/train.py --model_type yolo --use_fe 1
    python training/train.py --model_type mediapipe --use_fe 0
    python training/train.py --model_type mediapipe --use_fe 1
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.Config import (  # noqa: E402
    BILSTM_CONFIG,
    CHECKPOINT_BILSTM_DIR,
    CLASSES,
    NUM_CLASSES,
    TRAIN_CONFIG,
    WINDOW_SIZE,
)
from models.BiLSTM.bilstm import build_model, load_checkpoint, save_checkpoint  # noqa: E402
from preprocessing.har_dataset import HARDataset  # noqa: E402
from training.metrics import compute_epoch_metrics  # noqa: E402
from training.plotting import plot_learning_curves  # noqa: E402
from training.utils import (  # noqa: E402
    compute_class_weights,
    count_parameters,
    get_alias_checkpoint_path,
    get_checkpoint_path,
    get_combo_display_name,
    get_combo_name,
    get_expected_input_dim,
    get_training_output_dir,
    parse_bool_flag,
    resolve_device,
    save_json,
    set_seed,
    to_json_safe,
)


def create_dataloaders(
    model_type: str,
    use_fe: bool,
    batch_size: int = TRAIN_CONFIG["batch_size"],
    num_workers: int = 0,
    seed: int = 42,
    keypoints_dir: Optional[Path] = None,
    smoke_subset_size: Optional[int] = None,
) -> Tuple[HARDataset, HARDataset, DataLoader, DataLoader]:
    """
    Initialize Train (augment=True) and Validation (augment=False) HARDatasets
    and their PyTorch DataLoaders.
    """
    train_dataset = HARDataset(
        split="train",
        model_type=model_type,
        use_fe=use_fe,
        window_size=WINDOW_SIZE,
        keypoints_dir=keypoints_dir,
        augment=True,
    )
    val_dataset = HARDataset(
        split="valid",
        model_type=model_type,
        use_fe=use_fe,
        window_size=WINDOW_SIZE,
        keypoints_dir=keypoints_dir,
        augment=False,
    )

    train_source: Any = train_dataset
    val_source: Any = val_dataset

    if smoke_subset_size is not None and smoke_subset_size > 0:
        # Stratified-like evenly spaced subset covering all classes for fast smoke test
        train_idx = np.linspace(0, len(train_dataset) - 1, min(smoke_subset_size, len(train_dataset)), dtype=int).tolist()
        val_idx = np.linspace(0, len(val_dataset) - 1, min(smoke_subset_size, len(val_dataset)), dtype=int).tolist()
        train_source = Subset(train_dataset, train_idx)
        val_source = Subset(val_dataset, val_idx)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_source,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_source,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_dataset, val_dataset, train_loader, val_loader


def _check_finite_gradients(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise RuntimeError(f"Non-finite gradient detected in parameter '{name}'.")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_grad_norm: float = TRAIN_CONFIG["max_grad_norm"],
    use_amp: bool = False,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Dict[str, float]:
    """
    Run one training epoch with gradient clipping and strict finiteness checks.
    Computes exact sample-weighted average loss and full-epoch Accuracy & Macro F1.
    """
    model.train()
    amp_enabled = bool(use_amp and device.type == "cuda")

    total_loss = 0.0
    total_samples = 0
    grad_norms: List[float] = []
    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []

    for x, y, mask in loader:
        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)
        batch_size = int(y.size(0))

        optimizer.zero_grad(set_to_none=True)

        if amp_enabled:
            with torch.amp.autocast(device_type="cuda", enabled=True):
                logits, _ = model(x, mask=mask)
                loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss encountered: {loss.item()}")
            assert scaler is not None
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            _check_finite_gradients(model)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm))
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite gradient norm encountered: {grad_norm}")
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, _ = model(x, mask=mask)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss encountered: {loss.item()}")
            loss.backward()
            _check_finite_gradients(model)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm))
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite gradient norm encountered: {grad_norm}")
            optimizer.step()

        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        grad_norms.append(grad_norm)

        preds = torch.argmax(logits.detach(), dim=-1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(y.detach().cpu().numpy())

    if total_samples == 0:
        raise RuntimeError("Training DataLoader yielded 0 samples.")

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    epoch_metrics = compute_epoch_metrics(y_true, y_pred)

    return {
        "loss": total_loss / float(total_samples),
        "accuracy": epoch_metrics["accuracy"],
        "macro_f1": epoch_metrics["macro_f1"],
        "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
    }


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Evaluate model on a validation/test loader using model.eval() and inference_mode().
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []

    with torch.inference_mode():
        for x, y, mask in loader:
            x = x.to(device)
            y = y.to(device)
            mask = mask.to(device)
            batch_size = int(y.size(0))

            logits, _ = model(x, mask=mask)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite validation loss encountered: {loss.item()}")

            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(y.cpu().numpy())

    if total_samples == 0:
        raise RuntimeError("Validation DataLoader yielded 0 samples.")

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    epoch_metrics = compute_epoch_metrics(y_true, y_pred)

    return {
        "loss": total_loss / float(total_samples),
        "accuracy": epoch_metrics["accuracy"],
        "macro_f1": epoch_metrics["macro_f1"],
        "y_true": y_true,
        "y_pred": y_pred,
    }


def verify_checkpoint_reload(
    checkpoint_path: Path,
    expected_model_type: str,
    expected_use_fe: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Reload a saved checkpoint via load_checkpoint() and verify inference output shapes.
    """
    model, meta = load_checkpoint(checkpoint_path, device=str(device))
    expected_dim = get_expected_input_dim(expected_model_type, expected_use_fe)
    assert meta["model_type"] == expected_model_type, f"model_type mismatch: {meta['model_type']}"
    assert bool(meta["use_fe"]) is bool(expected_use_fe), f"use_fe mismatch: {meta['use_fe']}"
    assert int(meta["input_dim"]) == expected_dim, f"input_dim mismatch: {meta['input_dim']} vs {expected_dim}"

    dummy_x = torch.zeros((2, WINDOW_SIZE, expected_dim), dtype=torch.float32, device=device)
    dummy_mask = torch.ones((2, WINDOW_SIZE), dtype=torch.bool, device=device)
    with torch.inference_mode():
        logits, attn = model(dummy_x, mask=dummy_mask)

    assert tuple(logits.shape) == (2, NUM_CLASSES), f"Unexpected logits shape: {tuple(logits.shape)}"
    assert attn is not None and tuple(attn.shape) == (2, WINDOW_SIZE), f"Unexpected attn shape: {attn}"
    assert torch.isfinite(logits).all().item(), "Non-finite logits from reloaded checkpoint."
    assert torch.isfinite(attn).all().item(), "Non-finite attn_weights from reloaded checkpoint."

    return {
        "reloaded_ok": True,
        "logits_shape": list(logits.shape),
        "attn_shape": list(attn.shape),
        "checkpoint_meta_keys": sorted(list(meta.keys())),
    }


def train_model(
    model_type: str,
    use_fe: bool,
    epochs: int = TRAIN_CONFIG["epochs"],
    batch_size: int = TRAIN_CONFIG["batch_size"],
    lr: float = TRAIN_CONFIG["learning_rate"],
    weight_decay: float = TRAIN_CONFIG["weight_decay"],
    patience: int = TRAIN_CONFIG["patience"],
    max_grad_norm: float = TRAIN_CONFIG["max_grad_norm"],
    label_smoothing: float = TRAIN_CONFIG["label_smoothing"],
    seed: int = 42,
    device_arg: str = "auto",
    num_workers: int = 0,
    use_class_weights: bool = False,
    use_amp: bool = False,
    smoke_test: bool = False,
    output_dir: Optional[Path] = None,
    checkpoint_path: Optional[Path] = None,
    create_fe_alias: Optional[bool] = None,
    keypoints_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Full training entrypoint reusable from CLI, tuning scripts, and notebooks.

    - Selects best checkpoint by Validation Macro F1.
    - Exports history.csv, run_config.json, training_summary.json, learning_curves.png.
    - Copies official FE checkpoints to best_bilstm_{model_type}.pt when create_fe_alias is True.
    - Smoke test & custom output_dir runs keep checkpoints isolated from official checkpoints.
    """
    set_seed(seed)
    device = resolve_device(device_arg)
    combo_name = get_combo_name(model_type, use_fe)
    display_name = get_combo_display_name(model_type, use_fe)
    expected_dim = get_expected_input_dim(model_type, use_fe)

    # Resolve paths & isolation rules
    if output_dir is None:
        out_dir = get_training_output_dir(model_type, use_fe, smoke_test=smoke_test)
    else:
        out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint_path is not None:
        ckpt_path = Path(checkpoint_path)
    elif smoke_test:
        ckpt_path = out_dir / f"smoke_bilstm_{combo_name}.pt"
    else:
        ckpt_path = get_checkpoint_path(model_type, use_fe)

    if create_fe_alias is None:
        # Only create official FE alias on standard official training runs
        create_fe_alias = (not smoke_test) and use_fe and (checkpoint_path is None)

    effective_epochs = min(epochs, 2) if smoke_test else epochs
    smoke_subset_size = 256 if smoke_test else None

    if verbose:
        mode_str = "SMOKE TEST" if smoke_test else "TRAINING"
        print(
            f"\n[{mode_str}] {display_name} ({combo_name}) | input_dim={expected_dim} "
            f"| device={device} | epochs={effective_epochs} | bs={batch_size} "
            f"| lr={lr} | wd={weight_decay} | class_weights={use_class_weights} | amp={use_amp} | seed={seed}"
        )

    # 1. Datasets & DataLoaders
    train_ds, val_ds, train_loader, val_loader = create_dataloaders(
        model_type=model_type,
        use_fe=use_fe,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        keypoints_dir=keypoints_dir,
        smoke_subset_size=smoke_subset_size,
    )

    # Verify input dimensions from actual batch
    sample_x, sample_y, sample_mask = train_ds[0]
    assert sample_x.shape == (WINDOW_SIZE, expected_dim), (
        f"Dataset sample shape mismatch: got {tuple(sample_x.shape)}, expected {(WINDOW_SIZE, expected_dim)}"
    )
    assert sample_x.dtype == torch.float32
    assert sample_y.dtype == torch.int64
    assert sample_mask.dtype == torch.bool and sample_mask.shape == (WINDOW_SIZE,)

    # 2. Model
    model = build_model(model_type=model_type, use_fe=use_fe).to(device)
    param_counts = count_parameters(model)

    # 3. Loss (optional class weights computed strictly from training windows)
    class_weights_tensor: Optional[torch.Tensor] = None
    class_weights_list: Optional[List[float]] = None
    if use_class_weights:
        class_weights_tensor = compute_class_weights(train_ds, num_classes=NUM_CLASSES).to(device)
        class_weights_list = [round(float(w), 6) for w in class_weights_tensor.cpu().tolist()]

    criterion = nn.CrossEntropyLoss(
        weight=class_weights_tensor,
        label_smoothing=label_smoothing,
    )

    # 4. Optimizer & Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(effective_epochs, 1),
    )

    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

    hyperparams = {
        "optimizer": "AdamW",
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "scheduler": "CosineAnnealingLR",
        "t_max": int(effective_epochs),
        "label_smoothing": float(label_smoothing),
        "max_grad_norm": float(max_grad_norm),
        "batch_size": int(batch_size),
        "epochs": int(effective_epochs),
        "patience": int(patience),
        "seed": int(seed),
        "num_workers": int(num_workers),
        "use_class_weights": bool(use_class_weights),
        "class_weights": class_weights_list,
        "use_amp": bool(amp_enabled),
        "dropout": float(BILSTM_CONFIG["dropout"]),
        "bidirectional": bool(BILSTM_CONFIG["bidirectional"]),
    }

    run_config = {
        "combo_name": combo_name,
        "display_name": display_name,
        "model_type": model_type,
        "use_fe": bool(use_fe),
        "input_dim": int(expected_dim),
        "hidden_dim": int(model.hidden_dim),
        "num_layers": int(model.num_layers),
        "num_classes": int(model.num_classes),
        "use_attention": bool(model.use_attention),
        "window_size": int(WINDOW_SIZE),
        "classes": list(CLASSES),
        "device": str(device),
        "smoke_test": bool(smoke_test),
        "n_train_windows": int(len(train_ds)),
        "n_val_windows": int(len(val_ds)),
        "param_counts": param_counts,
        "checkpoint_path": str(ckpt_path.relative_to(REPO_ROOT).as_posix())
        if ckpt_path.is_relative_to(REPO_ROOT)
        else str(ckpt_path),
        "hyperparameters": hyperparams,
    }
    save_json(run_config, out_dir / "run_config.json")

    # 5. Training Loop with Early Stopping on Val Macro F1
    history_rows: List[Dict[str, Any]] = []
    best_val_macro_f1 = -1.0
    best_epoch = 0
    best_val_accuracy = 0.0
    best_val_loss = float("inf")
    no_improve_epochs = 0
    stopped_early = False

    train_start_time = time.perf_counter()

    for epoch in range(1, effective_epochs + 1):
        t0 = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            max_grad_norm=max_grad_norm,
            use_amp=amp_enabled,
            scaler=scaler,
        )
        val_stats = evaluate_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )
        scheduler.step()
        epoch_time = time.perf_counter() - t0

        row = {
            "epoch": int(epoch),
            "learning_rate": current_lr,
            "train_loss": float(train_stats["loss"]),
            "train_accuracy": float(train_stats["accuracy"]),
            "train_macro_f1": float(train_stats["macro_f1"]),
            "val_loss": float(val_stats["loss"]),
            "val_accuracy": float(val_stats["accuracy"]),
            "val_macro_f1": float(val_stats["macro_f1"]),
            "epoch_time_sec": float(epoch_time),
            "grad_norm": float(train_stats["grad_norm"]),
        }
        history_rows.append(row)

        improved = row["val_macro_f1"] > best_val_macro_f1
        if improved:
            best_val_macro_f1 = row["val_macro_f1"]
            best_epoch = epoch
            best_val_accuracy = row["val_accuracy"]
            best_val_loss = row["val_loss"]
            no_improve_epochs = 0

            extra_meta = to_json_safe(
                {
                    "epoch": int(best_epoch),
                    "val_macro_f1": float(best_val_macro_f1),
                    "val_accuracy": float(best_val_accuracy),
                    "val_loss": float(best_val_loss),
                    "seed": int(seed),
                    "training_hyperparameters": hyperparams,
                }
            )
            save_checkpoint(
                model=model,
                path=ckpt_path,
                model_type=model_type,
                use_fe=use_fe,
                window_size=WINDOW_SIZE,
                extra_meta=extra_meta,
            )
        else:
            no_improve_epochs += 1

        if verbose:
            star = " *" if improved else ""
            print(
                f"  Epoch {epoch:03d}/{effective_epochs:03d} | lr={current_lr:.2e} "
                f"| tr_loss={row['train_loss']:.4f} tr_f1={row['train_macro_f1']*100:5.2f}% "
                f"| val_loss={row['val_loss']:.4f} val_acc={row['val_accuracy']*100:5.2f}% "
                f"val_f1={row['val_macro_f1']*100:5.2f}% | grad={row['grad_norm']:.2f} "
                f"| {epoch_time:.1f}s{star}"
            )

        if no_improve_epochs >= patience:
            stopped_early = True
            if verbose:
                print(
                    f"  Early stopping triggered at epoch {epoch} "
                    f"(no Val Macro F1 improvement for {patience} epochs)."
                )
            break

    total_train_time = time.perf_counter() - train_start_time

    # 6. Copy official FE alias if requested
    alias_path: Optional[Path] = None
    if create_fe_alias and ckpt_path.exists():
        alias_path = get_alias_checkpoint_path(model_type, checkpoint_dir=ckpt_path.parent)
        shutil.copy2(ckpt_path, alias_path)

    # 7. Verify checkpoint reload & inference
    reload_verification = verify_checkpoint_reload(
        checkpoint_path=ckpt_path,
        expected_model_type=model_type,
        expected_use_fe=use_fe,
        device=device,
    )

    # 8. Export history CSV, learning curves PNG, and summary JSON
    history_df = pd.DataFrame(history_rows)
    history_csv_path = out_dir / "history.csv"
    history_df.to_csv(history_csv_path, index=False)

    curves_path = out_dir / "learning_curves.png"
    plot_learning_curves(
        history_df=history_df,
        best_epoch=best_epoch,
        title=f"Learning Curves — {display_name} (input_dim={expected_dim})",
        save_path=curves_path,
        dpi=300,
    )

    best_row = history_df[history_df["epoch"] == best_epoch].iloc[0].to_dict()
    training_summary = {
        "combo_name": combo_name,
        "display_name": display_name,
        "model_type": model_type,
        "use_fe": bool(use_fe),
        "input_dim": int(expected_dim),
        "smoke_test": bool(smoke_test),
        "seed": int(seed),
        "device": str(device),
        "epochs_completed": int(len(history_df)),
        "max_epochs": int(effective_epochs),
        "stopped_early": bool(stopped_early),
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_val_macro_f1),
        "best_val_accuracy": float(best_val_accuracy),
        "best_val_loss": float(best_val_loss),
        "best_epoch_train_loss": float(best_row["train_loss"]),
        "best_epoch_train_macro_f1": float(best_row["train_macro_f1"]),
        "mean_grad_norm": float(history_df["grad_norm"].mean()),
        "max_grad_norm_observed": float(history_df["grad_norm"].max()),
        "total_train_time_sec": float(total_train_time),
        "mean_epoch_time_sec": float(history_df["epoch_time_sec"].mean()),
        "param_counts": param_counts,
        "checkpoint_path": str(ckpt_path.relative_to(REPO_ROOT).as_posix())
        if ckpt_path.is_relative_to(REPO_ROOT)
        else str(ckpt_path),
        "alias_checkpoint_path": (
            str(alias_path.relative_to(REPO_ROOT).as_posix())
            if alias_path is not None and alias_path.is_relative_to(REPO_ROOT)
            else (str(alias_path) if alias_path is not None else None)
        ),
        "reload_verification": reload_verification,
        "hyperparameters": hyperparams,
    }
    save_json(training_summary, out_dir / "training_summary.json")

    if verbose:
        print(
            f"  [DONE] Best epoch={best_epoch} | Best Val Macro F1={best_val_macro_f1*100:.2f}% "
            f"| Total time={total_train_time:.1f}s | Checkpoint={ckpt_path}"
        )

    return {
        "training_summary": training_summary,
        "run_config": run_config,
        "history_df": history_df,
        "checkpoint_path": ckpt_path,
        "alias_checkpoint_path": alias_path,
        "output_dir": out_dir,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train HARBiLSTM + Temporal Attention for one of the 4 UP-Fall combos."
    )
    parser.add_argument("--model_type", type=str, required=True, choices=["yolo", "mediapipe"])
    parser.add_argument("--use_fe", type=parse_bool_flag, required=True, help="0 (No FE) or 1 (With FE)")
    parser.add_argument("--epochs", type=int, default=TRAIN_CONFIG["epochs"])
    parser.add_argument("--batch_size", type=int, default=TRAIN_CONFIG["batch_size"])
    parser.add_argument("--lr", type=float, default=TRAIN_CONFIG["learning_rate"])
    parser.add_argument("--weight_decay", type=float, default=TRAIN_CONFIG["weight_decay"])
    parser.add_argument("--patience", type=int, default=TRAIN_CONFIG["patience"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--class_weights", type=parse_bool_flag, default=False, help="0 or 1")
    parser.add_argument("--amp", type=parse_bool_flag, default=False, help="0 or 1")
    parser.add_argument("--smoke_test", action="store_true", help="Run isolated quick smoke test.")
    parser.add_argument("--output_dir", type=str, default=None, help="Optional custom artifact directory.")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Optional custom checkpoint path.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    train_model(
        model_type=args.model_type,
        use_fe=args.use_fe,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        device_arg=args.device,
        num_workers=args.num_workers,
        use_class_weights=args.class_weights,
        use_amp=args.amp,
        smoke_test=args.smoke_test,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        checkpoint_path=Path(args.checkpoint_path) if args.checkpoint_path else None,
        verbose=True,
    )


if __name__ == "__main__":
    main()
