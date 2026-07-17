from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from errors import InvalidSequenceError, NoValidLandmarksError
from feature_extractor import FeatureExtractor
from hand_detector import HandDetectionResult
from normalizer import LandmarkNormalizer
from pose_detector import PoseDetectionResult
from sequence_builder import SequenceBuilder
from sequence_validation import save_validated_sequence, validate_sequence
from video_reader import VideoReader


class StubReader:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames

    def read(self, video_path: str) -> list[np.ndarray]:
        return list(self._frames)

    def sample(
        self,
        frames: list[np.ndarray],
        sequence_length: int = 30,
    ) -> list[np.ndarray]:
        reader = VideoReader()
        return reader.sample(frames, sequence_length)


class StubHandDetector:
    def detect(self, frame: np.ndarray) -> HandDetectionResult:
        left = np.zeros((21, 3), dtype=np.float32)
        left[0] = [0.5, 0.5, 0.1]
        left[9] = [0.6, 0.6, 0.1]
        return HandDetectionResult(
            left=left,
            right=np.zeros((21, 3), dtype=np.float32),
            detected=True,
        )


class StubPoseDetector:
    def detect(self, frame: np.ndarray) -> PoseDetectionResult:
        pose = np.zeros((33, 4), dtype=np.float32)
        pose[11] = [0.4, 0.4, 0.0, 1.0]
        pose[12] = [0.6, 0.4, 0.0, 1.0]
        pose[0] = [0.5, 0.3, 0.0, 1.0]
        return PoseDetectionResult(
            pose=pose,
            detected=True,
        )


class EmptyHandDetector:
    def detect(self, frame: np.ndarray) -> HandDetectionResult:
        return HandDetectionResult(
            left=np.zeros((21, 3), dtype=np.float32),
            right=np.zeros((21, 3), dtype=np.float32),
            detected=False,
        )


class EmptyPoseDetector:
    def detect(self, frame: np.ndarray) -> PoseDetectionResult:
        return PoseDetectionResult(
            pose=np.zeros((33, 4), dtype=np.float32),
            detected=False,
        )


class PreprocessingRobustnessTests(unittest.TestCase):
    def test_video_reader_sample_does_not_mutate_input(self) -> None:
        reader = VideoReader()
        frames = [
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.ones((2, 2, 3), dtype=np.uint8),
        ]

        sampled = reader.sample(frames, sequence_length=4)

        self.assertEqual(len(frames), 2)
        self.assertEqual(len(sampled), 4)
        self.assertFalse(np.shares_memory(sampled[-1], frames[-1]))

    def test_feature_extractor_sanitizes_invalid_arrays(self) -> None:
        extractor = FeatureExtractor()
        hand = HandDetectionResult(
            left=np.full((21, 3), np.nan, dtype=np.float32),
            right=np.zeros((21, 2), dtype=np.float32),
            detected=True,
        )
        pose = PoseDetectionResult(
            pose=np.zeros((30, 4), dtype=np.float32),
            detected=True,
        )

        result = extractor.extract(hand, pose)

        self.assertEqual(result.feature.shape, (258,))
        self.assertTrue(np.all(result.feature == 0.0))
        self.assertFalse(result.success)

    def test_normalizer_preserves_missing_hands_as_zero(self) -> None:
        normalizer = LandmarkNormalizer()
        feature = np.zeros((258,), dtype=np.float32)
        pose = feature[126:].reshape(33, 4)
        pose[11] = [0.4, 0.4, 0.0, 1.0]
        pose[12] = [0.6, 0.4, 0.0, 1.0]
        pose[0] = [0.5, 0.3, 0.0, 1.0]

        normalized = normalizer.normalize(feature).feature

        self.assertTrue(np.all(normalized[:126] == 0.0))
        self.assertTrue(np.isfinite(normalized).all())

    def test_sequence_builder_pads_to_fixed_shape(self) -> None:
        frames = [
            np.zeros((4, 4, 3), dtype=np.uint8),
            np.ones((4, 4, 3), dtype=np.uint8),
            np.full((4, 4, 3), 2, dtype=np.uint8),
        ]
        builder = SequenceBuilder(
            sequence_length=30,
            reader=StubReader(frames),
            hand_detector=StubHandDetector(),
            pose_detector=StubPoseDetector(),
            extractor=FeatureExtractor(),
            normalizer=LandmarkNormalizer(),
        )

        result = builder.build_with_diagnostics("unused.mp4")

        self.assertEqual(result.sequence.shape, (30, 258))
        self.assertEqual(result.sequence.dtype, np.float32)
        self.assertEqual(result.diagnostics.source_frame_count, 3)
        self.assertEqual(result.diagnostics.sampled_frame_count, 3)
        self.assertGreater(result.diagnostics.valid_feature_frames, 0)

    def test_sequence_builder_skips_when_no_landmarks_exist(self) -> None:
        frames = [np.zeros((4, 4, 3), dtype=np.uint8)]
        builder = SequenceBuilder(
            sequence_length=30,
            reader=StubReader(frames),
            hand_detector=EmptyHandDetector(),
            pose_detector=EmptyPoseDetector(),
            extractor=FeatureExtractor(),
            normalizer=LandmarkNormalizer(),
        )

        with self.assertRaises(NoValidLandmarksError):
            builder.build_with_diagnostics("unused.mp4")

    def test_save_validated_sequence_removes_invalid_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "invalid.npy"

            with self.assertRaises(InvalidSequenceError):
                save_validated_sequence(
                    path,
                    np.zeros((10, 10), dtype=np.float32),
                )

            self.assertFalse(path.exists())

    def test_validate_sequence_rejects_infinite_values(self) -> None:
        sequence = np.zeros((30, 258), dtype=np.float32)
        sequence[0, 0] = np.inf

        with self.assertRaises(InvalidSequenceError):
            validate_sequence(sequence)


if __name__ == "__main__":
    unittest.main()
