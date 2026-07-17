"""Reusable training callbacks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

try:
    from .utils import save_checkpoint
except ImportError:
    from utils import save_checkpoint


@dataclass
class EarlyStopping:
    """Stop training when the monitored metric stops improving."""

    patience: int
    min_delta: float = 0.0
    mode: str = "max"

    def __post_init__(self) -> None:
        self.best_score: float | None = None
        self.num_bad_epochs = 0
        if self.mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")

    def step(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self._is_improvement(score):
            self.best_score = score
            self.num_bad_epochs = 0
            return False

        self.num_bad_epochs += 1
        return self.num_bad_epochs >= self.patience

    def _is_improvement(self, score: float) -> bool:
        if self.mode == "max":
            return score > self.best_score + self.min_delta
        return score < self.best_score - self.min_delta


@dataclass
class ModelCheckpoint:
    """Handle best and last checkpoint persistence."""

    best_path: Path
    last_path: Path
    mode: str = "max"

    def __post_init__(self) -> None:
        self.best_metric: float | None = None
        if self.mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")

    def save_last(self, state: dict) -> None:
        save_checkpoint(state, self.last_path)

    def save_best(self, state: dict, metric: float) -> bool:
        if self.best_metric is None or self._is_improvement(metric):
            self.best_metric = metric
            save_checkpoint(state, self.best_path)
            return True
        return False

    def _is_improvement(self, metric: float) -> bool:
        if self.mode == "max":
            return metric > self.best_metric
        return metric < self.best_metric


class LearningRateLogger:
    """Report current learning rates to optional TensorBoard writers."""

    @staticmethod
    def log(writer: object | None, optimizer: object, step: int) -> None:
        if writer is None:
            return
        learning_rate = optimizer.param_groups[0]["lr"]
        writer.add_scalar("train/learning_rate", learning_rate, step)
