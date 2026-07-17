"""
MediaPipe Detector

Detects:
- Left Hand
- Right Hand
- Pose

Returns normalized landmarks.

Author: Accessibility AI
"""

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np


HAND_POINTS = 21
POSE_POINTS = 33


@dataclass
class DetectionResult:
    left_hand: np.ndarray
    right_hand: np.ndarray
    pose: np.ndarray
    success: bool


class MediaPipeDetector:

    def __init__(
        self,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ):

        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def _empty_hand(self):
        return np.zeros((HAND_POINTS, 3), dtype=np.float32)

    def _empty_pose(self):
        return np.zeros((POSE_POINTS, 3), dtype=np.float32)

    def detect(self, frame_rgb):

        left_hand = self._empty_hand()
        right_hand = self._empty_hand()
        pose_landmarks = self._empty_pose()

        hand_results = self.hands.process(frame_rgb)

        if hand_results.multi_hand_landmarks:

            for landmarks, handedness in zip(
                hand_results.multi_hand_landmarks,
                hand_results.multi_handedness,
            ):

                coords = np.array(
                    [
                        [lm.x, lm.y, lm.z]
                        for lm in landmarks.landmark
                    ],
                    dtype=np.float32,
                )

                label = handedness.classification[0].label

                if label == "Left":
                    left_hand = coords
                else:
                    right_hand = coords

        pose_results = self.pose.process(frame_rgb)

        if pose_results.pose_landmarks:

            pose_landmarks = np.array(
                [
                    [lm.x, lm.y, lm.z]
                    for lm in pose_results.pose_landmarks.landmark
                ],
                dtype=np.float32,
            )

        success = (
            np.any(left_hand)
            or np.any(right_hand)
            or np.any(pose_landmarks)
        )

        return DetectionResult(
            left_hand=left_hand,
            right_hand=right_hand,
            pose=pose_landmarks,
            success=success,
        )

    def close(self):
        self.hands.close()
        self.pose.close()