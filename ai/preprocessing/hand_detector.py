"""
Hand Detector using MediaPipe Tasks

Returns:
{
    "left": np.ndarray (21,3),
    "right": np.ndarray (21,3),
    "detected": bool
}
"""

from dataclasses import dataclass

import mediapipe as mp
import numpy as np

from errors import MediaPipeProcessingError
from mediapipe_loader import get_hand_landmarker


HAND_POINTS = 21


@dataclass
class HandDetectionResult:
    left: np.ndarray
    right: np.ndarray
    detected: bool


class HandDetector:

    def __init__(self):
        self.detector = get_hand_landmarker()

    def _empty_hand(self) -> np.ndarray:
        return np.zeros((HAND_POINTS, 3), dtype=np.float32)

    def detect(self, frame_rgb: np.ndarray) -> HandDetectionResult:
        if frame_rgb is None or frame_rgb.size == 0:
            raise MediaPipeProcessingError("Hand detector received an empty frame.")

        try:
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=frame_rgb,
            )
            result = self.detector.detect(mp_image)
        except Exception as exc:
            raise MediaPipeProcessingError(
                "Hand detector inference failed."
            ) from exc

        left = self._empty_hand()
        right = self._empty_hand()

        if result.hand_landmarks:

            for hand_landmarks, handedness in zip(
                result.hand_landmarks,
                result.handedness,
            ):

                coords = np.array(
                    [
                        [lm.x, lm.y, lm.z]
                        for lm in hand_landmarks
                    ],
                    dtype=np.float32,
                )

                if coords.shape != (HAND_POINTS, 3) or not np.isfinite(coords).all():
                    raise MediaPipeProcessingError(
                        "Hand detector returned invalid landmark coordinates."
                    )

                label = handedness[0].category_name

                if label == "Left":
                    left = coords
                else:
                    right = coords

        detected = np.any(left) or np.any(right)

        return HandDetectionResult(
            left=left,
            right=right,
            detected=detected,
        )
