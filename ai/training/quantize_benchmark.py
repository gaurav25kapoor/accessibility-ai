"""Quantize and benchmark the exported ONNX models on CPU."""

from __future__ import annotations

import os
import time
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
from onnxruntime.quantization import QuantType, quantize_dynamic

try:
    from .config import ExperimentConfig
    from .utils import save_json
except ImportError:
    from config import ExperimentConfig
    from utils import save_json


def benchmark(path: str, sample: np.ndarray) -> dict[str, float | int]:
    process = psutil.Process()
    memory_before = process.memory_info().rss
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for _ in range(10):
        session.run(None, {"input": sample})
    latencies = []
    for _ in range(100):
        started = time.perf_counter()
        session.run(None, {"input": sample})
        latencies.append((time.perf_counter() - started) * 1000)
    average = float(np.mean(latencies))
    return {
        "model_size_bytes": os.path.getsize(path),
        "average_latency_ms": average,
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "fps": 1000.0 / average,
        "memory_delta_bytes": max(0, process.memory_info().rss - memory_before),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config) if args.config else ExperimentConfig()
    config.paths.ensure_directories()
    quantize_dynamic(
        str(config.paths.onnx_export_path),
        str(config.paths.quantized_onnx_path),
        weight_type=QuantType.QInt8,
    )
    rng = np.random.default_rng(42)
    sample = rng.standard_normal(
        (1, config.model.sequence_length, config.model.input_size),
        dtype=np.float32,
    )
    report = {
        "fp32": benchmark(str(config.paths.onnx_export_path), sample),
        "int8": benchmark(str(config.paths.quantized_onnx_path), sample),
        "input_shape": list(sample.shape),
        "provider": "CPUExecutionProvider",
    }
    save_json(config.paths.benchmark_path, report)
    config.paths.benchmark_report_path.write_text(
        "\n".join(
            [
                "# Benchmark Report",
                "",
                f"- Input shape: {report['input_shape']}",
                f"- FP32 latency: {report['fp32']['average_latency_ms']:.2f} ms",
                f"- INT8 latency: {report['int8']['average_latency_ms']:.2f} ms",
                f"- FP32 size: {report['fp32']['model_size_bytes']} bytes",
                f"- INT8 size: {report['int8']['model_size_bytes']} bytes",
                f"- Provider: {report['provider']}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
