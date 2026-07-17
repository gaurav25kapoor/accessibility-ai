"""
Sequence Builder

Converts one video into one normalized feature sequence.

Output Shape:
(sequence_length, feature_size)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from errors import MediaPipeProcessingError, NoValidLandmarksError
from feature_extractor import FEATURE_SIZE, FeatureExtractor
from hand_detector import HandDetectionResult, HandDetector
from normalizer import LandmarkNormalizer
from pose_detector import PoseDetectionResult, PoseDetector
from sequence_validation import save_validated_sequence, validate_sequence
from video_reader import VideoReader


@dataclass
class SequenceDiagnostics:
    source_frame_count: int
    sampled_frame_count: int
    valid_feature_frames: int
    hand_detected_frames: int
    pose_detected_frames: int
    mediapipe_failures: int
    warnings: list[str] = field(default_factory=list)


@dataclass
class SequenceResult:
    sequence: np.ndarray
    diagnostics: SequenceDiagnostics


class SequenceBuilder:
    def __init__(
        self,
        sequence_length: int = 30,
        reader: VideoReader | None = None,
        hand_detector: HandDetector | None = None,
        pose_detector: PoseDetector | None = None,
        extractor: FeatureExtractor | None = None,
        normalizer: LandmarkNormalizer | None = None,
    ) -> None:
        self.sequence_length = sequence_length
        self.reader = reader or VideoReader()
        self.hand_detector = hand_detector or HandDetector()
        self.pose_detector = pose_detector or PoseDetector()
        self.extractor = extractor or FeatureExtractor()
        self.normalizer = normalizer or LandmarkNormalizer()

    @staticmethod
    def _empty_hand_result() -> HandDetectionResult:
        return HandDetectionResult(
            left=np.zeros((21, 3), dtype=np.float32),
            right=np.zeros((21, 3), dtype=np.float32),
            detected=False,
        )

    @staticmethod
    def _empty_pose_result() -> PoseDetectionResult:
        return PoseDetectionResult(
            pose=np.zeros((33, 4), dtype=np.float32),
            detected=False,
        )

    def _pad_sequence(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        if not frames:
            return []

        padded = list(frames)
        while len(padded) < self.sequence_length:
            padded.append(padded[-1].copy())
        return padded

    def build_with_diagnostics(
        self,
        video_path: str | Path,
    ) -> SequenceResult:
        frames = self.reader.read(video_path)
        source_frame_count = len(frames)

        if source_frame_count > self.sequence_length:
            frames = self.reader.sample(frames, self.sequence_length)
        sampled_frame_count = len(frames)

        sequence_rows: list[np.ndarray] = []
        warnings: list[str] = []
        hand_detected_frames = 0
        pose_detected_frames = 0
        valid_feature_frames = 0
        mediapipe_failures = 0

        for index, frame in enumerate(frames):
            hand_result = self._empty_hand_result()
            pose_result = self._empty_pose_result()

            try:
                hand_result = self.hand_detector.detect(frame)
            except Exception as exc:
                mediapipe_failures += 1
                warnings.append(
                    f"frame={index} component=hand error={type(exc).__name__}: {exc}"
                )

            try:
                pose_result = self.pose_detector.detect(frame)
            except Exception as exc:
                mediapipe_failures += 1
                warnings.append(
                    f"frame={index} component=pose error={type(exc).__name__}: {exc}"
                )

            if hand_result.detected:
                hand_detected_frames += 1
            if pose_result.detected:
                pose_detected_frames += 1

            feature = self.extractor.extract(hand_result, pose_result)
            normalized = self.normalizer.normalize(feature.feature)
            sequence_rows.append(normalized.feature.astype(np.float32))

            if feature.success:
                valid_feature_frames += 1

        if valid_feature_frames == 0:
            if mediapipe_failures > 0:
                raise MediaPipeProcessingError(
                    "MediaPipe failed for all usable frames in this video."
                )
            raise NoValidLandmarksError(
                "No valid hand or pose landmarks were detected in this video."
            )

        sequence_rows = self._pad_sequence(sequence_rows)
        sequence = np.stack(sequence_rows).astype(np.float32)
        validate_sequence(
            sequence,
            sequence_length=self.sequence_length,
            feature_size=FEATURE_SIZE,
        )

        diagnostics = SequenceDiagnostics(
            source_frame_count=source_frame_count,
            sampled_frame_count=sampled_frame_count,
            valid_feature_frames=valid_feature_frames,
            hand_detected_frames=hand_detected_frames,
            pose_detected_frames=pose_detected_frames,
            mediapipe_failures=mediapipe_failures,
            warnings=warnings,
        )

        return SequenceResult(sequence=sequence, diagnostics=diagnostics)

    def build(self, video_path: str | Path) -> np.ndarray:
        return self.build_with_diagnostics(video_path).sequence

    def save(
        self,
        video_path: str | Path,
        output_path: str | Path,
    ) -> SequenceResult:
        result = self.build_with_diagnostics(video_path)
        destination = Path(output_path)
        save_validated_sequence(destination, result.sequence)
        return result
