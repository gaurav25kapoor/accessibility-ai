"""Typed preprocessing errors used for reporting and recovery."""

from __future__ import annotations

from pathlib import Path


class PreprocessingError(RuntimeError):
    """Base error for a video that cannot produce a training sequence."""


class MissingVideoError(PreprocessingError):
    def __init__(self, path: str | Path) -> None:
        super().__init__(f"Video file does not exist: {path}")


class UnreadableVideoError(PreprocessingError):
    pass


class CorruptedVideoError(PreprocessingError):
    pass


class ZeroFrameVideoError(PreprocessingError):
    pass


class MediaPipeProcessingError(PreprocessingError):
    pass


class NoValidLandmarksError(PreprocessingError):
    pass


class InvalidSequenceError(PreprocessingError):
    pass
