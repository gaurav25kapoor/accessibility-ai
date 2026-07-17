"""Evaluation script for the best sign language model checkpoint."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

try:
    from .config import ExperimentConfig
    from .dataset import create_dataloaders
    from .metrics import compute_classification_metrics
    from .model import SignLanguageRecognitionModel
    from .train import run_epoch
    from .utils import load_checkpoint, resolve_device, save_json
except ImportError:
    from config import ExperimentConfig
    from dataset import create_dataloaders
    from metrics import compute_classification_metrics
    from model import SignLanguageRecognitionModel
    from train import run_epoch
    from utils import load_checkpoint, resolve_device, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config) if args.config else ExperimentConfig()
    config.paths.ensure_directories()
    device = resolve_device(config.training.device)
    config.training.device = str(device)

    bundle, _, _, test_loader = create_dataloaders(config)
    state = load_checkpoint(config.paths.best_checkpoint_path, device)
    config = ExperimentConfig.from_dict(state["config"])
    config.training.device = str(device)
    config.model.num_classes = len(bundle.label_to_index)

    model = SignLanguageRecognitionModel(config.model).to(device)
    model.load_state_dict(state["model_state_dict"])
    criterion = nn.CrossEntropyLoss()

    metrics = run_epoch(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        optimizer=None,
        scaler=torch.amp.GradScaler(device="cuda", enabled=False),
        use_amp=False,
        gradient_clip_norm=config.training.gradient_clip_norm,
    )

    label_names = [
        label
        for label, _ in sorted(
            bundle.label_to_index.items(),
            key=lambda item: item[1],
        )
    ]
    summary = compute_classification_metrics(
        labels=metrics.labels,
        logits=metrics.logits,
        label_names=label_names,
    )
    summary["loss"] = metrics.loss
    save_json(config.paths.metrics_path, summary)
    save_json(config.paths.per_class_accuracy_path, summary["per_class_accuracy"])
    save_json(config.paths.top5_accuracy_path, {"top5_accuracy": summary["top_5_accuracy"]})
    config.paths.classification_report_path.write_text(
        summary["classification_report"],
        encoding="utf-8",
    )

    matrix = np.array(summary["confusion_matrix"])
    plt.figure(figsize=(14, 12))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_positions = np.arange(len(label_names))
    plt.xticks(tick_positions, label_names, rotation=90)
    plt.yticks(tick_positions, label_names)
    plt.tight_layout()
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.savefig(config.paths.confusion_matrix_path, dpi=200)
    plt.close()

    report = summary["per_class_accuracy"]
    ranked = sorted(report.items(), key=lambda item: item[1])
    matrix = np.asarray(summary["confusion_matrix"])
    probabilities = np.exp(metrics.logits - metrics.logits.max(axis=1, keepdims=True))
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    examples = []
    for index, (truth, predicted, confidence) in enumerate(
        zip(metrics.labels, predictions, confidences)
    ):
        examples.append(
            {
                "sample_index": index,
                "true": label_names[int(truth)],
                "predicted": label_names[int(predicted)],
                "confidence": float(confidence),
                "correct": bool(truth == predicted),
            }
        )
    confusions = []
    for true_index, predicted_index in np.dstack(
        np.unravel_index(np.argsort(matrix.ravel())[::-1], matrix.shape)
    )[0]:
        if true_index != predicted_index and matrix[true_index, predicted_index] > 0:
            confusions.append({
                "true": label_names[int(true_index)],
                "predicted": label_names[int(predicted_index)],
                "count": int(matrix[true_index, predicted_index]),
            })
        if len(confusions) == 10:
            break
    save_json(config.paths.error_analysis_path, {
        "most_confused_classes": confusions,
        "worst_performing_signs": dict(ranked[:10]),
        "best_performing_signs": dict(ranked[-10:][::-1]),
        "hard_examples": sorted(
            examples,
            key=lambda item: (item["correct"], -item["confidence"]),
        )[: config.evaluation.hard_example_count],
        "easy_examples": sorted(
            [item for item in examples if item["correct"]],
            key=lambda item: item["confidence"],
            reverse=True,
        )[: config.evaluation.hard_example_count],
        "precision_recall_per_class": summary["per_class_metrics"],
    })
    config.paths.evaluation_report_path.write_text(
        "\n".join(
            [
                "# Evaluation Report",
                "",
                f"- Classes: {len(label_names)}",
                f"- Test loss: {metrics.loss:.4f}",
                f"- Top-1 accuracy: {summary['top_1_accuracy']:.4f}",
                f"- Top-3 accuracy: {summary['top_3_accuracy']:.4f}",
                f"- Top-5 accuracy: {summary['top_5_accuracy']:.4f}",
                f"- Macro/weighted F1: {summary['f1']:.4f}",
                f"- Most confused pairs: {confusions[:5]}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
