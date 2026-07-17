"""Dataset scanning, stratified splitting, and DataLoader creation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Iterable
import hashlib

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

try:
    from .config import ExperimentConfig
except ImportError:
    from config import ExperimentConfig


EXPECTED_SHAPE = (30, 258)


@dataclass(frozen=True)
class SequenceSample:
    """Single dataset item metadata."""

    path: Path
    label_name: str
    label_index: int


@dataclass
class DatasetBundle:
    """Grouped dataset splits and label metadata."""

    train_dataset: "SignLanguageDataset"
    val_dataset: "SignLanguageDataset"
    test_dataset: "SignLanguageDataset"
    label_to_index: dict[str, int]
    index_to_label: dict[int, str]
    class_counts: dict[int, int]
    class_weights: torch.Tensor


def validate_dataset(config: ExperimentConfig) -> dict:
    """Exhaustively validate tensors, labels, duplicates, and split balance."""

    samples, label_to_index = scan_sequence_samples(
        config.paths.sequence_dir,
        config.paths.labels_path,
    )
    expected_shape = (config.model.sequence_length, config.model.input_size)
    invalid: list[dict[str, str]] = []
    hashes: dict[str, list[str]] = {}
    class_counts: dict[str, int] = {label: 0 for label in label_to_index}
    sample_labels = {sample.label_name for sample in samples}
    missing_label_entries = sorted(sample_labels - set(label_to_index))
    labels_without_samples = sorted(set(label_to_index) - sample_labels)
    for sample in samples:
        class_counts[sample.label_name] += 1
        try:
            array = np.load(sample.path, allow_pickle=False)
            if array.shape != expected_shape:
                raise ValueError(f"shape={array.shape}")
            if array.dtype != np.float32:
                raise ValueError(f"dtype={array.dtype}")
            if not np.isfinite(array).all():
                raise ValueError("contains NaN or Inf")
            digest = hashlib.sha256(array.tobytes()).hexdigest()
            hashes.setdefault(digest, []).append(str(sample.path))
        except (OSError, ValueError) as exc:
            invalid.append({"path": str(sample.path), "reason": str(exc)})

    duplicates = [paths for paths in hashes.values() if len(paths) > 1]
    deduplicated_samples = remove_duplicate_samples(samples)
    deduplicated_hashes: set[str] = set()
    duplicate_training_samples = 0
    for sample in deduplicated_samples:
        array = np.load(sample.path, allow_pickle=False)
        digest = hashlib.sha256(array.tobytes()).hexdigest()
        if digest in deduplicated_hashes:
            duplicate_training_samples += 1
        deduplicated_hashes.add(digest)
    train, val, test = stratified_split_samples(
        deduplicated_samples, config.splits.train_ratio, config.splits.val_ratio,
        config.splits.test_ratio, config.training.seed,
    )
    split_counts: dict[str, dict[str, int]] = {}
    for name, split in (("train", train), ("val", val), ("test", test)):
        counts = {label: 0 for label in label_to_index}
        for sample in split:
            counts[sample.label_name] += 1
        split_counts[name] = counts
    disjoint = (
        len({str(s.path) for s in train + val + test})
        == len(deduplicated_samples)
    )
    result = {
        "valid": (
            not invalid
            and disjoint
            and not missing_label_entries
            and not labels_without_samples
            and duplicate_training_samples == 0
        ),
        "total_samples": len(samples),
        "training_samples_after_duplicate_exclusion": len(deduplicated_samples),
        "total_classes": len(label_to_index),
        "expected_shape": list(expected_shape),
        "expected_dtype": "float32",
        "invalid_samples": invalid,
        "raw_duplicate_groups": duplicates,
        "raw_duplicate_samples": sum(len(group) - 1 for group in duplicates),
        "duplicate_training_samples": duplicate_training_samples,
        "missing_label_entries": missing_label_entries,
        "labels_without_samples": labels_without_samples,
        "labels_match_directories": not missing_label_entries and not labels_without_samples,
        "splits_disjoint_and_complete": disjoint,
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "samples_per_class": class_counts,
        "split_class_counts": split_counts,
    }
    return result


def remove_duplicate_samples(samples: list[SequenceSample]) -> list[SequenceSample]:
    """Keep one deterministic representative for each identical tensor."""

    unique: list[SequenceSample] = []
    seen: set[str] = set()
    for sample in samples:
        array = np.load(sample.path, allow_pickle=False)
        digest = hashlib.sha256(array.tobytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            unique.append(sample)
    return unique


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def scan_sequence_samples(
    sequence_dir: Path,
    labels_path: Path | None = None,
) -> tuple[list[SequenceSample], dict[str, int]]:
    """Scan the sequence directory and build label encodings."""

    class_dirs = sorted(path for path in sequence_dir.iterdir() if path.is_dir())
    label_to_index = load_label_mapping(labels_path, class_dirs)

    samples: list[SequenceSample] = []
    for class_dir in class_dirs:
        label_name = class_dir.name
        if label_name not in label_to_index:
            continue
        label_index = label_to_index[label_name]
        for sample_path in sorted(class_dir.glob("*.npy")):
            samples.append(
                SequenceSample(
                    path=sample_path,
                    label_name=label_name,
                    label_index=label_index,
                )
            )

    if not samples:
        raise FileNotFoundError(
            f"No sequence files were found in {sequence_dir}"
        )

    return samples, label_to_index


def load_label_mapping(
    labels_path: Path | None,
    class_dirs: list[Path],
) -> dict[str, int]:
    """Load label mapping from either training or dataset_v2 label schema."""

    if labels_path is not None and labels_path.exists():
        payload = json.loads(labels_path.read_text(encoding="utf-8"))
        if "label_to_index" in payload:
            return {
                str(label): int(index)
                for label, index in payload["label_to_index"].items()
            }
        if all(str(key).isdigit() for key in payload):
            return {
                str(label): int(index)
                for index, label in payload.items()
            }
    return {
        class_dir.name: index
        for index, class_dir in enumerate(class_dirs)
    }


def save_label_mapping(
    label_to_index: dict[str, int],
    labels_path: Path,
) -> None:
    payload = {
        "label_to_index": label_to_index,
        "index_to_label": {
            str(index): label for label, index in label_to_index.items()
        },
    }
    _save_json(labels_path, payload)


def _round_count(count: int, ratio: float) -> int:
    return int(round(count * ratio))


def stratified_split_samples(
    samples: Iterable[SequenceSample],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[SequenceSample], list[SequenceSample], list[SequenceSample]]:
    """Create reproducible per-class splits while preserving label balance."""

    del train_ratio  # train gets the remainder after val and test allocation.

    grouped: dict[int, list[SequenceSample]] = {}
    for sample in samples:
        grouped.setdefault(sample.label_index, []).append(sample)

    rng = random.Random(seed)
    train_samples: list[SequenceSample] = []
    val_samples: list[SequenceSample] = []
    test_samples: list[SequenceSample] = []

    for class_samples in grouped.values():
        class_samples = list(class_samples)
        rng.shuffle(class_samples)
        count = len(class_samples)

        test_count = _round_count(count, test_ratio)
        val_count = _round_count(count, val_ratio)

        if count >= 3:
            test_count = max(1, test_count)
            val_count = max(1, val_count)

        while test_count + val_count >= count and count >= 3:
            if test_count >= val_count and test_count > 1:
                test_count -= 1
            elif val_count > 1:
                val_count -= 1
            else:
                break

        train_count = count - val_count - test_count
        if train_count <= 0:
            raise ValueError(
                "Unable to create non-empty training split for every class."
            )

        train_samples.extend(class_samples[:train_count])
        val_samples.extend(
            class_samples[train_count : train_count + val_count]
        )
        test_samples.extend(class_samples[train_count + val_count :])

    return train_samples, val_samples, test_samples


def save_split_manifest(
    train_samples: list[SequenceSample],
    val_samples: list[SequenceSample],
    test_samples: list[SequenceSample],
    path: Path,
) -> None:
    payload = {
        "train": [str(sample.path) for sample in train_samples],
        "val": [str(sample.path) for sample in val_samples],
        "test": [str(sample.path) for sample in test_samples],
    }
    _save_json(path, payload)


class TensorAugmenter:
    """Applies lightweight online augmentation to training tensors."""

    def __init__(self, config: ExperimentConfig, seed: int) -> None:
        self.config = config.augmentation
        self.rng = np.random.default_rng(seed)

    def __call__(self, sequence: np.ndarray) -> np.ndarray:
        if not self.config.enabled:
            return sequence
        augmented = sequence.astype(np.float32).copy()
        if self.config.temporal_shift_max > 0:
            shift = int(
                self.rng.integers(
                    -self.config.temporal_shift_max,
                    self.config.temporal_shift_max + 1,
                )
            )
            augmented = np.roll(augmented, shift=shift, axis=0)
        if self.config.frame_dropout_rate > 0:
            dropout = self.rng.random(len(augmented)) < self.config.frame_dropout_rate
            for index in np.where(dropout)[0]:
                augmented[index] = augmented[max(index - 1, 0)]
        if self.config.random_mask_rate > 0:
            mask = self.rng.random(augmented.shape) < self.config.random_mask_rate
            augmented[mask] = 0.0
        if self.config.gaussian_noise_std > 0:
            augmented += self.rng.normal(
                0.0,
                self.config.gaussian_noise_std,
                size=augmented.shape,
            ).astype(np.float32)
        return np.nan_to_num(augmented.astype(np.float32))


class SignLanguageDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch dataset for pre-extracted sign language sequences."""

    def __init__(
        self,
        samples: list[SequenceSample],
        expected_shape: tuple[int, int],
        augmenter: TensorAugmenter | None = None,
    ) -> None:
        self.samples = samples
        self.expected_shape = expected_shape
        self.augmenter = augmenter

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        sequence = np.load(sample.path, allow_pickle=False)

        if sequence.shape != self.expected_shape:
            raise ValueError(
                f"Expected shape {self.expected_shape}, received {sequence.shape} "
                f"for sample {sample.path}"
            )

        sequence = np.asarray(sequence, dtype=np.float32)
        if not np.isfinite(sequence).all():
            raise ValueError(f"Invalid values found in {sample.path}")
        if self.augmenter is not None:
            sequence = self.augmenter(sequence)

        sequence_tensor = torch.from_numpy(sequence)
        label_tensor = torch.tensor(sample.label_index, dtype=torch.long)
        return sequence_tensor, label_tensor


def build_dataset_bundle(config: ExperimentConfig) -> DatasetBundle:
    """Scan dataset, save metadata, and construct split datasets."""

    config.paths.ensure_directories()
    samples, label_to_index = scan_sequence_samples(
        config.paths.sequence_dir,
        config.paths.labels_path,
    )
    samples = remove_duplicate_samples(samples)
    samples = rebalance_samples(samples, config)

    train_samples, val_samples, test_samples = stratified_split_samples(
        samples=samples,
        train_ratio=config.splits.train_ratio,
        val_ratio=config.splits.val_ratio,
        test_ratio=config.splits.test_ratio,
        seed=config.training.seed,
    )
    save_split_manifest(
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        path=config.paths.splits_path,
    )

    index_to_label = {
        index: label for label, index in label_to_index.items()
    }
    expected_shape = (config.model.sequence_length, config.model.input_size)
    class_counts = count_by_class(train_samples)
    class_weights = build_class_weights(class_counts, len(label_to_index))

    return DatasetBundle(
        train_dataset=SignLanguageDataset(
            train_samples,
            expected_shape=expected_shape,
            augmenter=TensorAugmenter(config, config.training.seed),
        ),
        val_dataset=SignLanguageDataset(val_samples, expected_shape=expected_shape),
        test_dataset=SignLanguageDataset(test_samples, expected_shape=expected_shape),
        label_to_index=label_to_index,
        index_to_label=index_to_label,
        class_counts=class_counts,
        class_weights=class_weights,
    )


def count_by_class(samples: list[SequenceSample]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for sample in samples:
        counts[sample.label_index] = counts.get(sample.label_index, 0) + 1
    return counts


def build_class_weights(class_counts: dict[int, int], num_classes: int) -> torch.Tensor:
    counts = np.asarray(
        [class_counts.get(index, 0) for index in range(num_classes)],
        dtype=np.float32,
    )
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights[counts == 0] = 0.0
    weights = weights / max(float(np.mean(weights[weights > 0])), 1e-8)
    return torch.tensor(weights, dtype=torch.float32)


def rebalance_samples(
    samples: list[SequenceSample],
    config: ExperimentConfig,
) -> list[SequenceSample]:
    strategy = config.balancing.strategy
    if strategy not in {"oversample", "undersample"}:
        return samples
    grouped: dict[int, list[SequenceSample]] = {}
    for sample in samples:
        grouped.setdefault(sample.label_index, []).append(sample)
    rng = random.Random(config.training.seed)
    if not grouped:
        return samples
    if strategy == "oversample":
        target = max(len(items) for items in grouped.values())
        balanced: list[SequenceSample] = []
        for items in grouped.values():
            balanced.extend(items)
            balanced.extend(rng.choices(items, k=target - len(items)))
        rng.shuffle(balanced)
        return balanced
    target = min(len(items) for items in grouped.values())
    if config.balancing.max_undersample_per_class is not None:
        target = min(target, config.balancing.max_undersample_per_class)
    balanced = []
    for items in grouped.values():
        balanced.extend(rng.sample(items, k=min(target, len(items))))
    rng.shuffle(balanced)
    return balanced


def create_dataloaders(
    config: ExperimentConfig,
) -> tuple[DatasetBundle, DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test DataLoaders."""

    bundle = build_dataset_bundle(config)
    num_workers = config.training.num_workers
    pin_memory = (
        config.training.pin_memory
        and config.training.device != "cpu"
    )
    persistent_workers = (
        config.training.persistent_workers and num_workers > 0
    )

    train_sampler = None
    train_shuffle = True
    if config.balancing.strategy == "weighted_sampler":
        sample_weights = [
            float(bundle.class_weights[sample.label_index].item())
            for sample in bundle.train_dataset.samples
        ]
        train_sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_shuffle = False

    train_loader = DataLoader(
        bundle.train_dataset,
        batch_size=config.training.batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        bundle.val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    test_loader = DataLoader(
        bundle.test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    return bundle, train_loader, val_loader, test_loader
