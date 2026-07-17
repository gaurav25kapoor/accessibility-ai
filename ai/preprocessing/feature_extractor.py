"""
Feature Extractor

Converts MediaPipe detections into a single feature vector.

Output:

Left Hand  : 21x3 = 63
Right Hand : 21x3 = 63
Pose        : 33x4 = 132

Total = 258 Features
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from hand_detector import HandDetectionResult
from pose_detector import PoseDetectionResult


FEATURE_SIZE = 258


@dataclass
class FeatureResult:

    feature: np.ndarray

    success: bool


class FeatureExtractor:
    @staticmethod
    def _sanitize(
        array: np.ndarray,
        shape: Tuple[int, ...],
    ) -> np.ndarray:
        candidate = np.asarray(array, dtype=np.float32)

        if candidate.shape != shape:
            return np.zeros(shape, dtype=np.float32)

        if not np.isfinite(candidate).all():
            return np.zeros(shape, dtype=np.float32)

        return candidate
    def extract(
        self,
        hand: HandDetectionResult,
        pose: PoseDetectionResult,
    ) -> FeatureResult:
        left = self._sanitize(hand.left, (21, 3)).flatten()
        right = self._sanitize(hand.right, (21, 3)).flatten()
        body = self._sanitize(pose.pose, (33, 4)).flatten()

        feature = np.concatenate(
            [
                left,
                right,
                body,
            ]
        ).astype(np.float32)

        if feature.shape != (FEATURE_SIZE,):
            feature = np.zeros((FEATURE_SIZE,), dtype=np.float32)

        success = bool(np.any(left) or np.any(right) or np.any(body))

        return FeatureResult(
            feature=feature,
            success=success,
        )
