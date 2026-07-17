"""Phase-one dataset integrity validation."""

from __future__ import annotations

import json

try:
    from .config import ExperimentConfig
    from .dataset import validate_dataset
    from .utils import save_json
except ImportError:
    from config import ExperimentConfig
    from dataset import validate_dataset
    from utils import save_json


def main() -> int:
    config = ExperimentConfig()
    config.paths.ensure_directories()
    report = validate_dataset(config)
    save_json(config.paths.dataset_validation_path, report)
    print(json.dumps(report, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
