"""Summarize completed learning-rate trials."""

from __future__ import annotations

import json

try:
    from .config import ExperimentConfig
    from .utils import save_json
except ImportError:
    from config import ExperimentConfig
    from utils import save_json


def main() -> int:
    config = ExperimentConfig()
    rates = {"lr_1e-3": 1e-3, "lr_5e-4": 5e-4, "lr_3e-4": 3e-4, "lr_1e-4": 1e-4}
    trials = []
    for name, rate in rates.items():
        path = config.paths.checkpoint_dir / "lr_trials" / name / "training_history.json"
        history = json.loads(path.read_text(encoding="utf-8"))["history"]
        trials.append({"learning_rate": rate, "best_validation_accuracy": max(
            row["val_accuracy"] for row in history), "epochs": len(history)})
    selected = max(trials, key=lambda trial: trial["best_validation_accuracy"])
    save_json(config.paths.report_dir / "learning_rate_tuning.json", {
        "trials": trials, "selected_learning_rate": selected["learning_rate"]})
    print(selected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
