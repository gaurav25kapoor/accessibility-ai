"""Centralized configuration for training and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal


@dataclass
class SplitConfig:
    """Dataset split ratios."""

    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    def validate(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, received {total:.6f}"
            )


@dataclass
class ModelConfig:
    """Sequence model hyperparameters."""

    input_size: int = 258
    sequence_length: int = 30
    lstm_hidden_size_1: int = 256
    lstm_hidden_size_2: int = 128
    attention_heads: int = 4
    mlp_hidden_size: int = 256
    dropout: float = 0.3
    num_classes: int = 0


@dataclass
class TrainingConfig:
    """Optimization and runtime settings."""

    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    epochs: int = 100
    early_stopping_patience: int = 15
    gradient_clip_norm: float = 1.0
    num_workers: int = 4
    pin_memory: bool = False
    persistent_workers: bool = False
    mixed_precision: bool = False
    gradient_accumulation_steps: int = 1
    warmup_epochs: int = 5
    scheduler: Literal["cosine", "none"] = "cosine"
    use_ema: bool = True
    ema_decay: float = 0.999
    checkpoint_averaging: int = 3
    deterministic: bool = False
    lr_finder: bool = False
    lr_finder_steps: int = 100
    seed: int = 42
    device: str = "auto"


@dataclass
class BalancingConfig:
    """Class balancing strategy for training."""

    strategy: Literal["none", "weighted_sampler", "class_weights", "oversample", "undersample"] = "weighted_sampler"
    max_undersample_per_class: int | None = None


@dataclass
class AugmentationConfig:
    """Online tensor-space augmentation used only for training samples."""

    enabled: bool = False
    gaussian_noise_std: float = 0.005
    temporal_shift_max: int = 2
    frame_dropout_rate: float = 0.03
    random_mask_rate: float = 0.01


@dataclass
class EvaluationConfig:
    """Evaluation report settings."""

    top_k: tuple[int, ...] = (1, 3, 5)
    confidence_bins: int = 10
    hard_example_count: int = 25


@dataclass
class ExportConfig:
    """ONNX export and validation settings."""

    opset_version: int = 17
    parity_atol: float = 1e-5
    dynamic_batch: bool = True


@dataclass
class InferenceConfig:
    """Inference validation settings."""

    top_k: int = 5


@dataclass
class LoggingConfig:
    """Training logs and generated artifact settings."""

    write_tensorboard: bool = True
    write_csv: bool = True
    write_reports: bool = True


@dataclass
class PathConfig:
    """Filesystem layout for the training pipeline."""

    root_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent
    )

    def __post_init__(self) -> None:
        self.sequence_dir = self.root_dir / "dataset_v2" / "sequences"
        self.labels_dir = self.root_dir / "dataset_v2" / "labels"
        self.labels_path = self.labels_dir / "labels.json"
        self.splits_path = self.labels_dir / "splits.json"
        self.checkpoint_dir = self.root_dir / "models"
        self.best_checkpoint_path = self.checkpoint_dir / "best_model.pth"
        self.last_checkpoint_path = self.checkpoint_dir / "last_model.pth"
        self.history_path = self.checkpoint_dir / "training_history.json"
        self.tensorboard_dir = self.root_dir / "runs"
        self.export_dir = self.root_dir / "exports"
        self.report_dir = self.root_dir / "reports"
        self.metrics_path = self.report_dir / "metrics.json"
        self.training_config_path = self.report_dir / "training_config.json"
        self.model_metadata_path = self.export_dir / "model_metadata.json"
        self.dataset_summary_export_path = self.export_dir / "dataset_summary.json"
        self.preprocessing_config_export_path = self.export_dir / "preprocessing_config.json"
        self.onnx_metadata_path = self.export_dir / "onnx_metadata.json"
        self.csv_log_path = self.report_dir / "training_log.csv"
        self.classification_report_path = (
            self.report_dir / "classification_report.txt"
        )
        self.confusion_matrix_path = (
            self.report_dir / "confusion_matrix.png"
        )
        self.dataset_validation_path = self.report_dir / "dataset_validation.json"
        self.per_class_accuracy_path = self.report_dir / "per_class_accuracy.json"
        self.top5_accuracy_path = self.report_dir / "top5_accuracy.json"
        self.error_analysis_path = self.report_dir / "error_analysis.json"
        self.benchmark_path = self.report_dir / "inference_benchmark.json"
        self.training_curves_path = self.report_dir / "training_curves.png"
        self.training_report_path = self.report_dir / "training_report.md"
        self.evaluation_report_path = self.report_dir / "evaluation_report.md"
        self.benchmark_report_path = self.report_dir / "benchmark_report.md"
        self.deployment_report_path = self.report_dir / "deployment_report.md"
        self.ready_for_production_path = self.report_dir / "ready_for_production.md"
        self.onnx_export_path = self.export_dir / "sign_language_fp32.onnx"
        self.quantized_onnx_path = self.export_dir / "sign_language_int8.onnx"

    def ensure_directories(self) -> None:
        for path in (
            self.labels_dir,
            self.checkpoint_dir,
            self.tensorboard_dir,
            self.export_dir,
            self.report_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class ExperimentConfig:
    """Full experiment configuration shared across scripts."""

    paths: PathConfig = field(default_factory=PathConfig)
    splits: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    balancing: BalancingConfig = field(default_factory=BalancingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:
        self.splits.validate()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return self._stringify_paths(payload)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExperimentConfig":
        paths = PathConfig(root_dir=Path(payload.get("paths", {}).get("root_dir", Path(__file__).resolve().parent.parent)))
        splits = SplitConfig(**payload.get("splits", {}))
        model = ModelConfig(**payload.get("model", {}))
        training = TrainingConfig(**payload.get("training", {}))
        balancing = BalancingConfig(**payload.get("balancing", {}))
        augmentation = AugmentationConfig(**payload.get("augmentation", {}))
        evaluation_payload = payload.get("evaluation", {})
        if "top_k" in evaluation_payload:
            evaluation_payload["top_k"] = tuple(evaluation_payload["top_k"])
        evaluation = EvaluationConfig(**evaluation_payload)
        export = ExportConfig(**payload.get("export", {}))
        inference = InferenceConfig(**payload.get("inference", {}))
        logging = LoggingConfig(**payload.get("logging", {}))
        return cls(
            paths=paths,
            splits=splits,
            model=model,
            training=training,
            balancing=balancing,
            augmentation=augmentation,
            evaluation=evaluation,
            export=export,
            inference=inference,
            logging=logging,
        )

    @classmethod
    def from_json(cls, path: Path) -> "ExperimentConfig":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @staticmethod
    def _stringify_paths(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {
                key: ExperimentConfig._stringify_paths(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [ExperimentConfig._stringify_paths(item) for item in value]
        return value
