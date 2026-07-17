"""Training entry point for the sign language recognition model."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import amp
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

try:
    from .callbacks import EarlyStopping, LearningRateLogger, ModelCheckpoint
    from .config import ExperimentConfig
    from .dataset import create_dataloaders
    from .metrics import compute_classification_metrics
    from .model import SignLanguageRecognitionModel
    from .utils import (
        format_eta,
        load_checkpoint,
        maybe_create_summary_writer,
        resolve_device,
        save_json,
        seed_everything,
        serialize_config,
    )
except ImportError:
    from callbacks import EarlyStopping, LearningRateLogger, ModelCheckpoint
    from config import ExperimentConfig
    from dataset import create_dataloaders
    from metrics import compute_classification_metrics
    from model import SignLanguageRecognitionModel
    from utils import (
        format_eta,
        load_checkpoint,
        maybe_create_summary_writer,
        resolve_device,
        save_json,
        seed_everything,
        serialize_config,
    )


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float
    logits: np.ndarray
    labels: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--trial-name")
    return parser.parse_args()


def run_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: amp.GradScaler,
    use_amp: bool,
    gradient_clip_norm: float,
    gradient_accumulation_steps: int = 1,
    scheduler: LambdaLR | None = None,
) -> EpochMetrics:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    if training:
        optimizer.zero_grad(set_to_none=True)

    for step, (sequences, labels) in enumerate(tqdm(dataloader, leave=False), start=1):
        sequences = sequences.to(device)
        labels = labels.to(device)

        with amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(sequences)
            loss = criterion(logits, labels)
            scaled_loss = loss / max(gradient_accumulation_steps, 1)

        if training and optimizer is not None:
            scaler.scale(scaled_loss).backward()
            if step % gradient_accumulation_steps == 0 or step == len(dataloader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=gradient_clip_norm,
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()

        total_loss += float(loss.item()) * labels.size(0)
        predictions = logits.argmax(dim=1)
        total_correct += int((predictions == labels).sum().item())
        total_examples += labels.size(0)
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

    return EpochMetrics(
        loss=total_loss / max(total_examples, 1),
        accuracy=total_correct / max(total_examples, 1),
        logits=np.concatenate(all_logits, axis=0),
        labels=np.concatenate(all_labels, axis=0),
    )


def build_checkpoint_state(
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    scaler: amp.GradScaler,
    config: ExperimentConfig,
    history: list[dict[str, Any]],
    label_to_index: dict[str, int],
    best_val_accuracy: float,
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": serialize_config(config),
        "history": history,
        "label_to_index": label_to_index,
        "best_val_accuracy": best_val_accuracy,
    }


class EMA:
    """Exponential moving average for model weights."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

    def update(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(
                    parameter.detach(),
                    alpha=1.0 - self.decay,
                )

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "shadow": self.shadow}


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: ExperimentConfig,
    steps_per_epoch: int,
) -> LambdaLR:
    total_steps = max(config.training.epochs * steps_per_epoch, 1)
    warmup_steps = max(config.training.warmup_epochs * steps_per_epoch, 0)

    def lr_lambda(step: int) -> float:
        if config.training.scheduler == "none":
            return 1.0
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + np.cos(np.pi * min(max(progress, 0.0), 1.0)))

    return LambdaLR(optimizer, lr_lambda)


def append_csv_log(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> int:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config) if args.config else ExperimentConfig()
    if args.learning_rate is not None:
        config.training.learning_rate = args.learning_rate
    if args.epochs is not None:
        config.training.epochs = args.epochs
    if args.trial_name:
        trial_dir = config.paths.checkpoint_dir / "lr_trials" / args.trial_name
        trial_dir.mkdir(parents=True, exist_ok=True)
        config.paths.best_checkpoint_path = trial_dir / "best_model.pth"
        config.paths.last_checkpoint_path = trial_dir / "last_model.pth"
        config.paths.history_path = trial_dir / "training_history.json"
        config.paths.tensorboard_dir = config.paths.tensorboard_dir / args.trial_name
        config.paths.metrics_path = trial_dir / "validation_metrics.json"
    config.paths.ensure_directories()
    seed_everything(config.training.seed)
    if config.training.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    device = resolve_device(config.training.device)
    config.training.device = str(device)

    bundle, train_loader, val_loader, _ = create_dataloaders(config)
    config.model.num_classes = len(bundle.label_to_index)

    model = SignLanguageRecognitionModel(config.model).to(device)
    criterion_weight = None
    if config.balancing.strategy == "class_weights":
        criterion_weight = bundle.class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=criterion_weight)
    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    steps_per_epoch = max(
        int(np.ceil(len(train_loader) / max(config.training.gradient_accumulation_steps, 1))),
        1,
    )
    scheduler = build_scheduler(optimizer, config, steps_per_epoch)
    use_amp = config.training.mixed_precision and device.type == "cuda"
    scaler = amp.GradScaler(device="cuda", enabled=use_amp)
    writer = maybe_create_summary_writer(config.paths.tensorboard_dir)
    if writer is None:
        print(
            "TensorBoard logging is disabled because the 'tensorboard' "
            "package is not installed in the active environment."
        )
    early_stopping = EarlyStopping(
        patience=config.training.early_stopping_patience,
        mode="max",
    )
    checkpoint = ModelCheckpoint(
        best_path=config.paths.best_checkpoint_path,
        last_path=config.paths.last_checkpoint_path,
        mode="max",
    )

    start_epoch = 0
    history: list[dict[str, Any]] = []
    best_val_accuracy = 0.0
    ema = EMA(model, config.training.ema_decay) if config.training.use_ema else None
    save_json(config.paths.training_config_path, serialize_config(config))

    if args.resume and config.paths.last_checkpoint_path.exists():
        state = load_checkpoint(config.paths.last_checkpoint_path, device)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        history = list(state.get("history", []))
        best_val_accuracy = float(state.get("best_val_accuracy", 0.0))
        checkpoint.best_metric = best_val_accuracy

    started_at = time.perf_counter()

    try:
        for epoch in range(start_epoch, config.training.epochs):
            train_metrics = run_epoch(
                model=model,
                dataloader=train_loader,
                criterion=criterion,
                device=device,
                optimizer=optimizer,
                scaler=scaler,
                use_amp=use_amp,
                gradient_clip_norm=config.training.gradient_clip_norm,
                gradient_accumulation_steps=config.training.gradient_accumulation_steps,
                scheduler=scheduler,
            )
            if ema is not None:
                ema.update(model)
            val_metrics = run_epoch(
                model=model,
                dataloader=val_loader,
                criterion=criterion,
                device=device,
                optimizer=None,
                scaler=scaler,
                use_amp=use_amp,
                gradient_clip_norm=config.training.gradient_clip_norm,
            )

            epoch_summary = {
                "epoch": epoch + 1,
                "train_loss": train_metrics.loss,
                "train_accuracy": train_metrics.accuracy,
                "val_loss": val_metrics.loss,
                "val_accuracy": val_metrics.accuracy,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            history.append(epoch_summary)
            if config.logging.write_csv:
                append_csv_log(config.paths.csv_log_path, epoch_summary)

            if writer is not None:
                writer.add_scalar("train/loss", train_metrics.loss, epoch + 1)
                writer.add_scalar(
                    "train/accuracy",
                    train_metrics.accuracy,
                    epoch + 1,
                )
                writer.add_scalar("val/loss", val_metrics.loss, epoch + 1)
                writer.add_scalar(
                    "val/accuracy",
                    val_metrics.accuracy,
                    epoch + 1,
                )
            LearningRateLogger.log(writer, optimizer, epoch + 1)

            best_val_accuracy = max(best_val_accuracy, val_metrics.accuracy)
            state = build_checkpoint_state(
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                config=config,
                history=history,
                label_to_index=bundle.label_to_index,
                best_val_accuracy=best_val_accuracy,
            )
            if ema is not None:
                state["ema_state_dict"] = ema.state_dict()
            checkpoint.save_last(state)
            checkpoint.save_best(state, val_metrics.accuracy)
            save_json(config.paths.history_path, {"history": history})

            eta = format_eta(
                epoch_index=epoch,
                total_epochs=config.training.epochs,
                elapsed_seconds=time.perf_counter() - started_at,
            )
            print(
                f"Epoch {epoch + 1:03d}/{config.training.epochs:03d} | "
                f"Loss {train_metrics.loss:.4f} | "
                f"Accuracy {train_metrics.accuracy:.4f} | "
                f"Val Loss {val_metrics.loss:.4f} | "
                f"Val Accuracy {val_metrics.accuracy:.4f} | "
                f"ETA {eta}"
            )

            if early_stopping.step(val_metrics.accuracy):
                print("Early stopping triggered.")
                break

    except KeyboardInterrupt:
        print("Training interrupted. Saving resumable checkpoint...")
        state = build_checkpoint_state(
            epoch=max(start_epoch - 1, len(history) - 1, 0),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            config=config,
            history=history,
            label_to_index=bundle.label_to_index,
            best_val_accuracy=best_val_accuracy,
        )
        checkpoint.save_last(state)
        save_json(config.paths.history_path, {"history": history})
        return 1
    finally:
        if writer is not None:
            writer.close()

    label_names = [
        label for label, _ in sorted(bundle.label_to_index.items(), key=lambda item: item[1])
    ]
    val_summary = compute_classification_metrics(
        labels=val_metrics.labels,
        logits=val_metrics.logits,
        label_names=label_names,
    )
    save_json(config.paths.metrics_path, val_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
