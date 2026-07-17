"""Utility helpers shared across the training pipeline."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_preference: str) -> torch.device:
    """Resolve the runtime device from a config string."""

    if device_preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_preference)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_checkpoint(state: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(
    path: Path,
    device: torch.device,
) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def serialize_config(config: Any) -> dict[str, Any]:
    if hasattr(config, "to_dict"):
        return config.to_dict()
    if is_dataclass(config):
        return asdict(config)
    raise TypeError("Config object is not serializable.")


def format_eta(
    epoch_index: int,
    total_epochs: int,
    elapsed_seconds: float,
) -> str:
    completed_epochs = epoch_index + 1
    average_epoch_time = elapsed_seconds / max(completed_epochs, 1)
    remaining_epochs = max(total_epochs - completed_epochs, 0)
    remaining_seconds = average_epoch_time * remaining_epochs
    return time.strftime("%H:%M:%S", time.gmtime(remaining_seconds))


def maybe_create_summary_writer(log_dir: Path) -> object | None:
    """Create a TensorBoard SummaryWriter when available."""

    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception:
        return None

    log_dir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(log_dir))
