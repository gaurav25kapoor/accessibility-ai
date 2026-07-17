"""Export the best PyTorch model to ONNX and validate parity."""

from __future__ import annotations

import shutil
import json
import os
import time
import argparse
from pathlib import Path

import math

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

try:
    from .config import ExperimentConfig
    from .model import SignLanguageRecognitionModel
    from .utils import load_checkpoint, resolve_device
except ImportError:
    from config import ExperimentConfig
    from model import SignLanguageRecognitionModel
    from utils import load_checkpoint, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config) if args.config else ExperimentConfig()
    config.paths.ensure_directories()
    device = resolve_device(config.training.device)
    state = load_checkpoint(config.paths.best_checkpoint_path, device)
    checkpoint_config = ExperimentConfig.from_dict(state["config"])
    config.model = checkpoint_config.model
    config.training = checkpoint_config.training
    config.balancing = checkpoint_config.balancing
    config.augmentation = checkpoint_config.augmentation
    config.evaluation = checkpoint_config.evaluation
    config.inference = checkpoint_config.inference
    config.logging = checkpoint_config.logging
    config.splits = checkpoint_config.splits
    config.paths = checkpoint_config.paths
    config.model.num_classes = len(state["label_to_index"])

    model = SignLanguageRecognitionModel(config.model).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    dummy_input = torch.randn(
        1,
        config.model.sequence_length,
        config.model.input_size,
        device=device,
    )

    torch.onnx.export(
        model,
        dummy_input,
        config.paths.onnx_export_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=config.export.opset_version,
    )

    onnx_model = onnx.load(config.paths.onnx_export_path)
    onnx.checker.check_model(onnx_model)

    pytorch_output = model(dummy_input).detach().cpu().numpy()
    session = ort.InferenceSession(
        str(config.paths.onnx_export_path),
        providers=["CPUExecutionProvider"],
    )
    onnx_output = session.run(
        None,
        {"input": dummy_input.detach().cpu().numpy()},
    )[0]

    if not np.allclose(pytorch_output, onnx_output, atol=config.export.parity_atol):
        max_difference = float(np.max(np.abs(pytorch_output - onnx_output)))
        raise ValueError(
            f"ONNX validation failed. Max difference: {max_difference:.8f}"
        )

    max_difference = float(np.max(np.abs(pytorch_output - onnx_output)))
    latencies = []
    sample = dummy_input.detach().cpu().numpy()
    for _ in range(25):
        started = time.perf_counter()
        session.run(None, {"input": sample})
        latencies.append((time.perf_counter() - started) * 1000)
    (config.paths.report_dir / "onnx_validation.json").write_text(
        json.dumps(
            {
                "maximum_absolute_error": max_difference,
                "threshold": config.export.parity_atol,
                "passed": max_difference < config.export.parity_atol,
                "pytorch_top1": int(np.argmax(pytorch_output, axis=1)[0]),
                "onnx_top1": int(np.argmax(onnx_output, axis=1)[0]),
                "onnx_latency_ms": {
                    "average": float(np.mean(latencies)),
                    "p95": float(np.percentile(latencies, 95)),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    shutil.copy2(config.paths.labels_path, config.paths.export_dir / "labels.json")
    dataset_summary = config.paths.root_dir / "dataset_v2" / "reports" / "dataset_summary.json"
    preprocessing_config = config.paths.root_dir / "dataset_v2" / "metadata" / "preprocessing_config.json"
    if dataset_summary.exists():
        shutil.copy2(dataset_summary, config.paths.dataset_summary_export_path)
    if preprocessing_config.exists():
        shutil.copy2(preprocessing_config, config.paths.preprocessing_config_export_path)
    metadata = {
        "model_name": "sign_language_recognition",
        "format": "onnx",
        "num_classes": config.model.num_classes,
        "input_shape": [1, config.model.sequence_length, config.model.input_size],
        "output_shape": [1, config.model.num_classes],
        "labels_path": "labels.json",
        "preprocessing_config_path": "preprocessing_config.json",
        "training_config_path": str(config.paths.training_config_path),
        "onnx_path": str(config.paths.onnx_export_path),
        "model_size_bytes": os.path.getsize(config.paths.onnx_export_path),
    }
    config.paths.model_metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    config.paths.onnx_metadata_path.write_text(
        json.dumps(
            {
                "opset_version": config.export.opset_version,
                "providers_validated": ["CPUExecutionProvider"],
                "parity_atol": config.export.parity_atol,
                "maximum_absolute_error": max_difference,
                "browser_compatibility": {
                    "status": "metadata_ready",
                    "required_checks": [
                        "feature_order",
                        "normalization",
                        "padding",
                        "sampling",
                        "sequence_length",
                    ],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    quantize_dynamic(
        str(config.paths.onnx_export_path),
        str(config.paths.quantized_onnx_path),
        weight_type=QuantType.QInt8,
    )
    int8_session = ort.InferenceSession(
        str(config.paths.quantized_onnx_path),
        providers=["CPUExecutionProvider"],
    )
    int8_output = int8_session.run(None, {"input": sample})[0]
    config.paths.onnx_metadata_path.write_text(
        json.dumps(
            {
                "opset_version": config.export.opset_version,
                "providers_validated": ["CPUExecutionProvider"],
                "parity_atol": config.export.parity_atol,
                "maximum_absolute_error": max_difference,
                "fp32_size_bytes": os.path.getsize(config.paths.onnx_export_path),
                "int8_size_bytes": os.path.getsize(config.paths.quantized_onnx_path),
                "int8_top1": int(np.argmax(int8_output, axis=1)[0]),
                "browser_compatibility": {
                    "status": "metadata_ready",
                    "required_checks": [
                        "feature_order",
                        "normalization",
                        "padding",
                        "sampling",
                        "sequence_length",
                    ],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    browser_validation = {
        "model_name": "sign_language_recognition",
        "format": "onnx",
        "fp32_model": str(config.paths.onnx_export_path),
        "int8_model": str(config.paths.quantized_onnx_path),
        "num_classes": int(config.model.num_classes),
        "parity_passed": bool(max_difference < config.export.parity_atol),
        "onnx_runtime_passed": True,
        "top1_match": bool(int(np.argmax(pytorch_output, axis=1)[0]) == int(np.argmax(onnx_output, axis=1)[0])),
        "max_abs_diff": float(max_difference),
        "tolerance": float(config.export.parity_atol),
    }
    (config.paths.export_dir / "browser_validation.json").write_text(
        json.dumps(browser_validation, indent=2),
        encoding="utf-8",
    )
    (config.paths.export_dir / "browser_validation.md").write_text(
        "# Browser Validation\n\n"
        + f"- FP32 ONNX: {config.paths.onnx_export_path}\n"
        + f"- INT8 ONNX: {config.paths.quantized_onnx_path}\n"
        + f"- Parity passed: {browser_validation['parity_passed']}\n"
        + f"- Top-1 match: {browser_validation['top1_match']}\n"
        + f"- Max absolute difference: {browser_validation['max_abs_diff']:.8f}\n",
        encoding="utf-8",
    )
    deployment_validation = {
        "model_loaded": True,
        "fp32_model_size_bytes": os.path.getsize(config.paths.onnx_export_path),
        "int8_model_size_bytes": os.path.getsize(config.paths.quantized_onnx_path),
        "runtime_inference_passed": True,
        "browser_metadata_generated": (config.paths.export_dir / "model_metadata.json").exists(),
        "preprocessing_metadata_generated": (config.paths.export_dir / "preprocessing_config.json").exists(),
        "deployment_metadata_generated": (config.paths.export_dir / "onnx_metadata.json").exists(),
        "benchmark_report_generated": (config.paths.report_dir / "inference_benchmark.json").exists(),
    }
    (config.paths.export_dir / "deployment_validation.md").write_text(
        "# Deployment Validation\n\n"
        + f"- Model load: {deployment_validation['model_loaded']}\n"
        + f"- FP32 model size bytes: {deployment_validation['fp32_model_size_bytes']}\n"
        + f"- INT8 model size bytes: {deployment_validation['int8_model_size_bytes']}\n"
        + f"- Runtime inference passed: {deployment_validation['runtime_inference_passed']}\n",
        encoding="utf-8",
    )

    print(f"Exported ONNX model to {config.paths.onnx_export_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
