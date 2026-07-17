"""
Pose Detector using MediaPipe Tasks

Returns:
{
    pose : (33,4)
    detected : bool
}
"""

from dataclasses import dataclass

import mediapipe as mp
import numpy as np

from errors import MediaPipeProcessingError
from mediapipe_loader import get_pose_landmarker

POSE_POINTS = 33


@dataclass
class PoseDetectionResult:
    pose: np.ndarray
    detected: bool


class PoseDetector:

    def __init__(self):
        self.detector = get_pose_landmarker()

    def _empty_pose(self) -> np.ndarray:
        return np.zeros((POSE_POINTS, 4), dtype=np.float32)

    def detect(self, frame_rgb: np.ndarray) -> PoseDetectionResult:
        if frame_rgb is None or frame_rgb.size == 0:
            raise MediaPipeProcessingError("Pose detector received an empty frame.")

        try:
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=frame_rgb,
            )
            result = self.detector.detect(mp_image)
        except Exception as exc:
            raise MediaPipeProcessingError(
                "Pose detector inference failed."
            ) from exc

        pose = self._empty_pose()

        if result.pose_landmarks:

            landmarks = result.pose_landmarks[0]

            pose = np.array(
                [
                    [
                        lm.x,
                        lm.y,
                        lm.z,
                        lm.visibility,
                    ]
                    for lm in landmarks
                ],
                dtype=np.float32,
            )

            if pose.shape != (POSE_POINTS, 4) or not np.isfinite(pose).all():
                raise MediaPipeProcessingError(
                    "Pose detector returned invalid landmark coordinates."
                )

        detected = np.any(pose)

        return PoseDetectionResult(
            pose=pose,
            detected=detected,
        )
