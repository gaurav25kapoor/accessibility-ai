"""Single-sample inference for PyTorch and exported sequences."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

try:
    from .config import ExperimentConfig
    from .model import SignLanguageRecognitionModel
    from .utils import load_checkpoint, load_json, resolve_device
except ImportError:
    from config import ExperimentConfig
    from model import SignLanguageRecognitionModel
    from utils import load_checkpoint, load_json, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("sample_path", type=str)
    parser.add_argument("--folder", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config) if args.config else ExperimentConfig()
    device = resolve_device(config.training.device)
    state = load_checkpoint(config.paths.best_checkpoint_path, device)
    config = ExperimentConfig.from_dict(state["config"])
    config.model.num_classes = len(state["label_to_index"])

    labels_payload = load_json(config.paths.labels_path)
    index_to_label = {
        int(index): label
        for index, label in labels_payload["index_to_label"].items()
    }

    model = SignLanguageRecognitionModel(config.model).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    sample_paths = (
        sorted(Path(args.sample_path).glob("*.npy"))
        if args.folder
        else [Path(args.sample_path)]
    )
    for sample_path in sample_paths:
        sequence = np.load(sample_path, allow_pickle=False).astype(np.float32)
        if sequence.shape != (config.model.sequence_length, config.model.input_size):
            raise ValueError(
                f"Expected shape {(config.model.sequence_length, config.model.input_size)}, "
                f"received {sequence.shape}"
            )

        tensor = torch.from_numpy(sequence).unsqueeze(0).to(device)
        probabilities = model.predict_proba(tensor).squeeze(0).detach().cpu().numpy()
        top_indices = probabilities.argsort()[::-1][: min(args.top_k, len(probabilities))]

        predicted_index = int(top_indices[0])
        print(f"Sample: {sample_path}")
        print(f"Predicted Sign: {index_to_label[predicted_index]}")
        print(f"Confidence: {probabilities[predicted_index]:.4f}")
        print(f"Top {len(top_indices)} predictions:")
        for index in top_indices:
            print(f"  {index_to_label[int(index)]}: {probabilities[int(index)]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
