"""
Dataset Extractor

Reads filtered_metadata.json
Converts every video into a normalized sequence
Saves .npy files

Author: Accessibility AI
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
from tqdm import tqdm

from errors import (
    CorruptedVideoError,
    InvalidSequenceError,
    MediaPipeProcessingError,
    MissingVideoError,
    NoValidLandmarksError,
    PreprocessingError,
    UnreadableVideoError,
    ZeroFrameVideoError,
)
from extraction_logging import ExtractionLogger
from sequence_builder import SequenceBuilder
from sequence_validation import validate_sequence


ROOT = Path(__file__).resolve().parent.parent
VIDEOS_DIR = ROOT / "dataset/raw/videos"
METADATA_PATH = ROOT / "dataset/processed/filtered_metadata.json"
OUTPUT_DIR = ROOT / "dataset/sequences"
LOG_DIR = ROOT / "logs"
REPORT_PATH = ROOT / "dataset_report.json"
SEQUENCE_LENGTH = 30
FEATURE_SIZE = 258


@dataclass
class ExtractionStats:
    total_videos: int = 0
    processed: int = 0
    skipped: int = 0
    missing_videos: int = 0
    corrupted_videos: int = 0
    mediapipe_failures: int = 0
    total_processing_time: float = 0.0
    total_sequence_length: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild sequences even when a valid .npy already exists.",
    )
    return parser.parse_args()


def load_metadata(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_builder(
    builder: SequenceBuilder | None,
) -> SequenceBuilder:
    return builder or SequenceBuilder(sequence_length=SEQUENCE_LENGTH)


def classify_failure(error: BaseException) -> str:
    if isinstance(error, MissingVideoError):
        return "missing_video"
    if isinstance(error, (CorruptedVideoError, ZeroFrameVideoError)):
        return "corrupted_video"
    if isinstance(error, UnreadableVideoError):
        return "unreadable_video"
    if isinstance(error, MediaPipeProcessingError):
        return "mediapipe_failure"
    if isinstance(error, NoValidLandmarksError):
        return "no_valid_landmarks"
    if isinstance(error, InvalidSequenceError):
        return "invalid_sequence"
    if isinstance(error, PreprocessingError):
        return "preprocessing_error"
    return "unexpected_error"


def update_failure_stats(stats: ExtractionStats, reason: str) -> None:
    stats.skipped += 1

    if reason == "missing_video":
        stats.missing_videos += 1
    elif reason in {"corrupted_video", "unreadable_video"}:
        stats.corrupted_videos += 1
    elif reason == "mediapipe_failure":
        stats.mediapipe_failures += 1


def validate_existing_sequence(path: Path) -> np.ndarray:
    sequence = np.load(path, allow_pickle=False)
    validate_sequence(
        sequence,
        sequence_length=SEQUENCE_LENGTH,
        feature_size=FEATURE_SIZE,
    )
    return sequence


def write_report(
    total_classes: int,
    stats: ExtractionStats,
    samples_per_class: Counter[str],
    skipped_reasons: Counter[str],
) -> None:
    report = {
        "total_classes": total_classes,
        "total_videos": stats.total_videos,
        "processed_samples": stats.processed,
        "skipped_samples": stats.skipped,
        "missing_videos": stats.missing_videos,
        "corrupted_videos": stats.corrupted_videos,
        "mediapipe_failures": stats.mediapipe_failures,
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "samples_per_class": dict(sorted(samples_per_class.items())),
        "average_sequence_length": (
            stats.total_sequence_length / stats.processed
            if stats.processed
            else 0.0
        ),
        "average_processing_time": (
            stats.total_processing_time / stats.processed
            if stats.processed
            else 0.0
        ),
        "feature_size": FEATURE_SIZE,
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    metadata = load_metadata(METADATA_PATH)
    builder: SequenceBuilder | None = None
    logger = ExtractionLogger(LOG_DIR)
    stats = ExtractionStats(
        total_videos=sum(
            len(sign["instances"])
            for sign in metadata
        )
    )
    skipped_reasons: Counter[str] = Counter()
    samples_per_class: Counter[str] = Counter()

    print("=" * 80)
    print("Building Dataset...")
    print("=" * 80)

    for sign in tqdm(metadata):
        gloss = sign["gloss"]
        save_dir = OUTPUT_DIR / gloss
        save_dir.mkdir(parents=True, exist_ok=True)

        for instance in sign["instances"]:
            video_id = instance["video_id"]
            video_path = VIDEOS_DIR / f"{video_id}.mp4"
            save_path = save_dir / f"{video_id}.npy"

            started_at = time.perf_counter()

            try:
                if save_path.exists() and not args.overwrite:
                    try:
                        sequence = validate_existing_sequence(save_path)
                        elapsed = time.perf_counter() - started_at
                        stats.processed += 1
                        stats.total_processing_time += elapsed
                        stats.total_sequence_length += int(sequence.shape[0])
                        samples_per_class[gloss] += 1
                        logger.success(video_id, gloss, elapsed)
                        continue
                    except InvalidSequenceError as invalid_cache:
                        save_path.unlink(missing_ok=True)
                        logger.warning(
                            video_id,
                            gloss,
                            f"cached_sequence_invalid={invalid_cache}",
                        )

                if not video_path.exists():
                    raise MissingVideoError(video_path)

                builder = get_builder(builder)
                result = builder.save(video_path, save_path)
                elapsed = time.perf_counter() - started_at

                stats.processed += 1
                stats.total_processing_time += elapsed
                stats.total_sequence_length += int(result.sequence.shape[0])
                samples_per_class[gloss] += 1
                logger.success(video_id, gloss, elapsed)

                for warning in result.diagnostics.warnings:
                    logger.warning(video_id, gloss, warning)

            except Exception as error:
                reason = classify_failure(error)
                skipped_reasons[reason] += 1
                update_failure_stats(stats, reason)
                save_path.unlink(missing_ok=True)
                logger.record_failure(
                    video_id=video_id,
                    gloss=gloss,
                    path=video_path,
                    error=error,
                    reason=reason,
                )

    write_report(len(metadata), stats, samples_per_class, skipped_reasons)

    print()
    print("=" * 80)
    print("Completed")
    print("=" * 80)
    print(f"Total videos          : {stats.total_videos}")
    print(f"Processed             : {stats.processed}")
    print(f"Skipped               : {stats.skipped}")
    print(f"Missing videos        : {stats.missing_videos}")
    print(f"Corrupted videos      : {stats.corrupted_videos}")
    print(f"MediaPipe failures    : {stats.mediapipe_failures}")
    print(
        "Average processing time: "
        f"{(stats.total_processing_time / stats.processed) if stats.processed else 0.0:.4f}s"
    )
    print("Samples per class     :", dict(sorted(samples_per_class.items())))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
