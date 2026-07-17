"""
Landmark Normalizer

Normalizes:
- Left Hand
- Right Hand
- Pose

Output:
258 normalized features
"""

from dataclasses import dataclass

import numpy as np

POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_NOSE = 0


@dataclass
class NormalizedFeature:
    feature: np.ndarray


class LandmarkNormalizer:
    @staticmethod
    def _is_valid_landmark_set(points: np.ndarray) -> bool:
        return bool(points.size and np.isfinite(points).all() and np.any(points))

    def normalize(self, feature: np.ndarray) -> NormalizedFeature:
        candidate = np.asarray(feature, dtype=np.float32)

        if candidate.shape != (258,) or not np.isfinite(candidate).all():
            return NormalizedFeature(
                np.zeros((258,), dtype=np.float32)
            )

        feature = candidate.copy()

        left = feature[:63].reshape(21, 3)
        right = feature[63:126].reshape(21, 3)
        pose = feature[126:].reshape(33, 4)
        left_present = self._is_valid_landmark_set(left)
        right_present = self._is_valid_landmark_set(right)
        pose_present_mask = np.any(pose[:, :3] != 0.0, axis=1)

        # ---------- Center ----------
        ls = pose[POSE_LEFT_SHOULDER, :2]
        rs = pose[POSE_RIGHT_SHOULDER, :2]

        if pose_present_mask[POSE_LEFT_SHOULDER] and pose_present_mask[POSE_RIGHT_SHOULDER]:
            center = (ls + rs) / 2.0
        elif pose_present_mask[POSE_NOSE]:
            center = pose[POSE_NOSE, :2]
        elif left_present:
            center = left[0, :2]
        elif right_present:
            center = right[0, :2]
        else:
            center = np.zeros((2,), dtype=np.float32)

        # ---------- Scale ----------
        if pose_present_mask[POSE_LEFT_SHOULDER] and pose_present_mask[POSE_RIGHT_SHOULDER]:
            scale = np.linalg.norm(ls - rs)
        elif left_present:
            scale = np.linalg.norm(left[0, :2] - left[9, :2])
        elif right_present:
            scale = np.linalg.norm(right[0, :2] - right[9, :2])
        else:
            scale = 1.0

        if scale < 1e-6:
            scale = 1.0

        # ---------- Normalize Hands ----------
        for hand, hand_present in ((left, left_present), (right, right_present)):
            if not hand_present:
                hand[:] = 0.0
                continue
            hand[:, 0] = (hand[:, 0] - center[0]) / scale
            hand[:, 1] = (hand[:, 1] - center[1]) / scale

        # ---------- Normalize Pose ----------
        if np.any(pose_present_mask):
            pose[pose_present_mask, 0] = (
                pose[pose_present_mask, 0] - center[0]
            ) / scale
            pose[pose_present_mask, 1] = (
                pose[pose_present_mask, 1] - center[1]
            ) / scale
            pose[pose_present_mask, 2] = pose[pose_present_mask, 2] / scale
        pose[~pose_present_mask] = 0.0

        normalized = np.concatenate(
            [
                left.flatten(),
                right.flatten(),
                pose.flatten(),
            ]
        ).astype(np.float32)

        normalized = np.nan_to_num(
            normalized,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        return NormalizedFeature(normalized)
