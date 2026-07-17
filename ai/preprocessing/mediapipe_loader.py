"""
MediaPipe Tasks Loader

Loads:
- Hand Landmarker
- Pose Landmarker

Uses singleton pattern so models are loaded only once.

Author: Accessibility AI
"""

import os
from pathlib import Path
from functools import lru_cache

os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
os.environ.setdefault("GLOG_logtostderr", "1")

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models" / "mediapipe"

HAND_MODEL = MODEL_DIR / "hand_landmarker.task"
POSE_MODEL = MODEL_DIR / "pose_landmarker_full.task"


def _check_models():

    if not HAND_MODEL.exists():
        raise FileNotFoundError(
            f"Hand model not found:\n{HAND_MODEL}"
        )

    if not POSE_MODEL.exists():
        raise FileNotFoundError(
            f"Pose model not found:\n{POSE_MODEL}"
        )


@lru_cache(maxsize=1)
def get_hand_landmarker():

    _check_models()

    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(HAND_MODEL),
            delegate=BaseOptions.Delegate.CPU,
        ),
        running_mode=RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    return HandLandmarker.create_from_options(options)


@lru_cache(maxsize=1)
def get_pose_landmarker():

    _check_models()

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(POSE_MODEL),
            delegate=BaseOptions.Delegate.CPU,
        ),
        running_mode=RunningMode.IMAGE,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    return PoseLandmarker.create_from_options(options)


def load_models():

    hand = get_hand_landmarker()

    pose = get_pose_landmarker()

    return hand, pose


def reset_models() -> None:
    """Clear singleton model instances for process recycling/tests."""

    get_hand_landmarker.cache_clear()
    get_pose_landmarker.cache_clear()
