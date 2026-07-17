
"""
Professional Video Reader

Responsibilities:
- Load videos
- Read metadata
- Extract frames
- Convert BGR → RGB
- Resize frames
- Sample frames
- Return consistent frame sequences

Author: Accessibility AI
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import numpy as np

from errors import (
    CorruptedVideoError,
    MissingVideoError,
    UnreadableVideoError,
    ZeroFrameVideoError,
)


SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float


class VideoReader:

    def __init__(
        self,
        target_size: tuple[int, int] = (640, 480),
    ):
        self.target_width = target_size[0]
        self.target_height = target_size[1]

    def validate(self, video_path: str | Path) -> Path:
        path = Path(video_path)

        if not path.exists():
            raise MissingVideoError(path)

        if not path.is_file():
            raise UnreadableVideoError(
                f"Video path is not a file: {path}"
            )

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise UnreadableVideoError(
                f"Unsupported file type: {path.suffix}"
            )

        if path.stat().st_size == 0:
            raise ZeroFrameVideoError(
                f"Video file is empty: {path}"
            )

        return path

    def info(self, video_path: str | Path) -> VideoInfo:
        path = self.validate(video_path)

        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise UnreadableVideoError(
                    f"OpenCV could not open video: {path}"
                )

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()

        duration = frame_count / fps if fps > 0 else 0.0

        return VideoInfo(
            path=path,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration=duration,
        )

    def read(
        self,
        video_path: str | Path,
    ) -> List[np.ndarray]:
        path = self.validate(video_path)

        cap = cv2.VideoCapture(str(path))
        frames: List[np.ndarray] = []
        try:
            if not cap.isOpened():
                raise UnreadableVideoError(
                    f"OpenCV could not open video for reading: {path}"
                )

            declared_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            while True:
                success, frame = cap.read()

                if not success:
                    break

                if frame is None or frame.size == 0:
                    continue

                try:
                    frame = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB,
                    )
                    frame = cv2.resize(
                        frame,
                        (
                            self.target_width,
                            self.target_height,
                        ),
                    )
                except cv2.error as exc:
                    raise CorruptedVideoError(
                        f"Failed to decode frame from video: {path}"
                    ) from exc

                if frame.ndim != 3 or frame.shape[2] != 3:
                    raise CorruptedVideoError(
                        f"Decoded frame has invalid shape {frame.shape}: {path}"
                    )

                frames.append(frame)
        finally:
            cap.release()

        if not frames:
            if declared_frames == 0:
                raise ZeroFrameVideoError(
                    f"Video contains zero frames: {path}"
                )

            raise CorruptedVideoError(
                f"Video has no readable frames: {path}"
            )

        return frames

    def sample(
        self,
        frames: List[np.ndarray],
        sequence_length: int = 30,
    ) -> List[np.ndarray]:

        if len(frames) == 0:
            return []

        if len(frames) == sequence_length:
            return list(frames)

        if len(frames) < sequence_length:
            padded = list(frames)

            while len(padded) < sequence_length:
                padded.append(padded[-1].copy())

            return padded

        indices = np.linspace(
            0,
            len(frames) - 1,
            sequence_length,
            dtype=int,
        )

        return [frames[i] for i in indices]
