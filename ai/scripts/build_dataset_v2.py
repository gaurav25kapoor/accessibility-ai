"""Build and audit the second-generation sign-language dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.dataset_v2.audit import audit_dataset
from ai.dataset_v2.config import DatasetV2Config
from ai.dataset_v2.generator import DatasetV2Builder
from ai.dataset_v2.manifest import ManifestStore
from ai.dataset_v2.runtime_extract import RuntimeStableExtractor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--selection-mode", choices=["all", "vocabulary", "top_n"])
    parser.add_argument("--target-classes", type=int)
    parser.add_argument("--vocabulary-pack")
    parser.add_argument("--vocabulary-file", type=Path)
    parser.add_argument("--min-videos-per-class", type=int)
    parser.add_argument(
        "--normalization-mode",
        choices=[
            "baseline",
            "torso_centered",
            "rotation_invariant",
            "dominant_hand_centered",
        ],
        default="baseline",
    )
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-batch-size", type=int, default=100)
    parser.add_argument("--max-worker-ram-mb", type=int, default=2048)
    parser.add_argument("--max-worker-retries", type=int, default=3)
    parser.add_argument("--stress-test-limit", type=int)
    parser.add_argument("--reset-runtime-counters", action="store_true")
    return parser.parse_args()


def apply_json_config(config: DatasetV2Config, path: Path | None) -> None:
    if path is None:
        return
    payload = json.loads(path.read_text(encoding="utf-8")).get("dataset", {})
    selection = payload.get("selection", {})
    for key, value in selection.items():
        if key == "vocabulary_file" and value is not None:
            value = Path(value)
        setattr(config.selection, key, value)
    augmentation = payload.get("augmentation", {})
    for key, value in augmentation.items():
        setattr(config.augmentation, key, value)
    crops = payload.get("crops", {})
    for key, value in crops.items():
        setattr(config.crops, key, value)
    if "normalization_mode" in payload:
        config.normalization_mode = payload["normalization_mode"]
    if "sequence_length" in payload:
        config.sequence_length = int(payload["sequence_length"])


def main() -> int:
    args = parse_args()
    config = DatasetV2Config()
    apply_json_config(config, args.config)
    if args.selection_mode is not None:
        config.selection.mode = args.selection_mode
    if args.target_classes is not None:
        config.selection.target_classes = args.target_classes
    if args.vocabulary_pack is not None:
        config.selection.vocabulary_pack = args.vocabulary_pack
    if args.vocabulary_file is not None:
        config.selection.vocabulary_file = args.vocabulary_file
    if args.min_videos_per_class is not None:
        config.selection.min_videos_per_class = args.min_videos_per_class
    config.normalization_mode = args.normalization_mode
    config.augmentation.enabled = args.augment
    config.overwrite = args.overwrite
    config.worker_count = args.workers
    config.worker_batch_size = args.worker_batch_size
    config.max_worker_ram_mb = args.max_worker_ram_mb
    config.max_worker_retries = args.max_worker_retries
    config.stress_test_limit = args.stress_test_limit
    config.paths.ensure_directories()

    if args.reset_runtime_counters:
        ManifestStore(
            manifest_path=config.paths.sequence_manifest_path,
            state_path=config.paths.runtime_state_path,
            failures_path=config.paths.failures_path,
        ).reset_runtime_counters()
        print(
            json.dumps(
                {
                    "audit": {"status": "skipped"},
                    "build": {"status": "runtime_counters_reset"},
                },
                indent=2,
            )
        )
        return 0

    audit = audit_dataset(config)
    config.paths.audit_path.write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    # Generate class_distribution.json
    class_dist_payload = {
        "class_distribution_summary": audit["class_distribution"],
        "class_imbalance": audit["class_imbalance"],
        "samples_per_class": audit["summary"]["samples_per_class"],
        "long_tail_classes": audit["long_tail_classes"]
    }
    config.paths.class_distribution_path.write_text(
        json.dumps(class_dist_payload, indent=2),
        encoding="utf-8",
    )

    # Generate dataset_statistics.json
    stats_payload = {
        "total_classes": audit["summary"]["total_classes"],
        "total_declared_videos": audit["summary"]["total_declared_videos"],
        "local_video_files": audit["summary"]["local_video_files"],
        "usable_classes": audit["summary"]["usable_classes"],
        "classes_meeting_threshold": audit["summary"]["classes_meeting_threshold"],
        "missing_videos": audit["missing_videos"],
        "average_duration_seconds": audit["summary"]["average_duration_seconds"],
        "average_frames_per_video": audit["summary"]["average_frames_per_video"],
        "average_fps": audit["average_fps"],
        "vocabulary_statistics": audit["vocabulary_statistics"]
    }
    stats_payload["average_frames_per_video"] = audit["summary"]["average_frames_per_video"]
    config.paths.dataset_statistics_path.write_text(
        json.dumps(stats_payload, indent=2),
        encoding="utf-8",
    )

    # Generate dataset_summary.md
    summary_md = f"""# Sign Language Dataset Audit Summary

## General Statistics
- **Total Declared Classes**: {stats_payload["total_classes"]}
- **Total Declared Videos**: {stats_payload["total_declared_videos"]}
- **Total Local Video Files**: {stats_payload["local_video_files"]}
- **Usable Classes (at least 1 video)**: {stats_payload["usable_classes"]}
- **Classes Meeting Threshold (>= {config.selection.min_videos_per_class} videos)**: {stats_payload["classes_meeting_threshold"]}

## Video Properties
- **Average Duration**: {stats_payload["average_duration_seconds"]:.2f} seconds
- **Average Frame Count**: {stats_payload["average_frames_per_video"]:.2f} frames
- **Average FPS**: {stats_payload["average_fps"]:.2f}

## Integrity & Quality
- **Duplicate Video IDs in Metadata**: {audit["summary"]["duplicate_video_ids"]}
- **Missing Videos**: {stats_payload["missing_videos"]["count"]}
- **Corrupted Videos**: {stats_payload["missing_videos"]["corrupted_count"]}
- **Invalid Metadata Entries**: {stats_payload["missing_videos"]["invalid_metadata_count"]}
- **Empty Subfolders**: {len(audit["empty_folders"])}

## Vocabulary Statistics
- **Unique Glosses**: {audit["vocabulary_statistics"]["vocabulary_size"]}
- **Phrase Glosses (Multi-word)**: {audit["vocabulary_statistics"]["phrase_glosses_count"]}
- **Synonym Groups Detected**: {audit["vocabulary_statistics"]["synonyms_detected_count"]}
"""
    config.paths.summary_path.write_text(summary_md, encoding="utf-8")


    build_summary: dict[str, object] = {"status": "skipped"}
    if args.audit_only:
        build_summary = {"status": "audit_only"}
    else:
        if args.select_only:
            selected = DatasetV2Builder.select_classes_from_config(config)
            build_summary = {
                "status": "select_only",
                "selected_classes": len(selected),
                "metadata_path": str(config.paths.filtered_metadata_path),
                "labels_path": str(config.paths.labels_path),
            }
        elif args.extract:
            extractor = RuntimeStableExtractor(config)
            build_summary = extractor.run()
        else:
            builder = DatasetV2Builder(config)
            build_summary = builder.build()

    print(json.dumps({"audit": audit["summary"], "build": build_summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
