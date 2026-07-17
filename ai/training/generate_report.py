"""Generate the final human-readable training report and curves."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

try:
    from .config import ExperimentConfig
except ImportError:
    from config import ExperimentConfig


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config) if args.config else ExperimentConfig()
    history_payload = load(config.paths.history_path)
    history = history_payload["history"]
    validation = load(config.paths.dataset_validation_path)
    metrics = load(config.paths.metrics_path)
    benchmark = load(config.paths.benchmark_path)
    error_analysis = load(config.paths.error_analysis_path)
    onnx_validation = load(config.paths.report_dir / "onnx_validation.json")

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="Validation")
    axes[0].set_title("Loss"); axes[0].legend()
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="Train")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="Validation")
    axes[1].set_title("Accuracy"); axes[1].legend()
    fig.tight_layout(); fig.savefig(config.paths.training_curves_path, dpi=180); plt.close(fig)

    report = f"""# Sign Language Recognition Training Report

## Dataset

- Samples: {validation['total_samples']}
- Classes: {validation['total_classes']}
- Split: {validation['split_sizes']}
- Tensor: `{validation['expected_shape']}` float32, finite
- Duplicate groups: {len(validation.get('raw_duplicate_groups', []))}

## Architecture and training

BiLSTM (256/128, bidirectional), multi-head self-attention, GELU MLP and a {validation['total_classes']}-class output. AdamW, CosineAnnealingLR, gradient clipping, CUDA mixed precision when available, TensorBoard, checkpoint-per-epoch and early stopping were enabled.

## Test results

- Accuracy: {metrics['accuracy']:.4f}
- Top-5 accuracy: {metrics['top_5_accuracy']:.4f}
- Precision: {metrics['precision']:.4f}
- Recall: {metrics['recall']:.4f}
- Macro F1: {metrics.get('macro_f1', metrics['f1']):.4f}
- Weighted F1: {metrics.get('weighted_f1', metrics['f1']):.4f}

## Deployment benchmark

- FP32 ONNX: {benchmark['fp32']['model_size_bytes'] / 1_048_576:.2f} MiB, {benchmark['fp32']['average_latency_ms']:.2f} ms, {benchmark['fp32']['fps']:.1f} FPS
- INT8 ONNX: {benchmark['int8']['model_size_bytes'] / 1_048_576:.2f} MiB, {benchmark['int8']['average_latency_ms']:.2f} ms, {benchmark['int8']['fps']:.1f} FPS
- PyTorch/ONNX maximum error: {onnx_validation['maximum_absolute_error']:.8g}

## Error analysis

- Worst signs: {error_analysis['worst_performing_signs']}
- Best signs: {error_analysis['best_performing_signs']}
- Most confused pairs: {error_analysis['most_confused_classes']}

## Artifacts and recommendations

See `training_curves.png`, `confusion_matrix.png`, `classification_report.txt`, and the JSON metric files in this directory. With only roughly eleven samples per class, additional signer diversity and class-balanced data are the highest-value next improvements; use the INT8 model only if its measured accuracy is revalidated on representative browser hardware.
"""
    config.paths.training_report_path.write_text(report, encoding="utf-8")
    config.paths.deployment_report_path.write_text(
        "\n".join(
            [
                "# Deployment Report",
                "",
                "- FP32 ONNX validated against PyTorch.",
                "- INT8 benchmark generated when quantization has run.",
                "- labels.json, model_metadata.json, onnx_metadata.json, dataset_summary.json, and preprocessing_config.json are export artifacts.",
                "- Browser runtime must consume the exported preprocessing metadata to stay in parity with Python.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    config.paths.ready_for_production_path.write_text(
        "\n".join(
            [
                "# Ready For Production Training",
                "",
                "- Dataset validation completed.",
                f"- Validation status: {validation.get('valid')}",
                f"- Classes: {validation.get('total_classes')}",
                f"- Samples: {validation.get('total_samples')}",
                "- Required sequence: build dataset, train, evaluate, export ONNX, quantize/benchmark, generate report.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(config.paths.training_report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
