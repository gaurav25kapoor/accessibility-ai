from pathlib import Path

from mediapipe_detector import MediaPipeDetector
from video_reader import VideoReader

ROOT = Path(__file__).resolve().parent.parent

VIDEO = ROOT / "dataset" / "raw" / "videos" / "example.mp4"

reader = VideoReader()

frames = reader.sample(reader.read(VIDEO))

detector = MediaPipeDetector()

print()

for i, frame in enumerate(frames):

    result = detector.detect(frame)

    print(
        f"Frame {i+1:02}",
        "Detected" if result.success else "No Detection",
        result.left_hand.shape,
        result.right_hand.shape,
        result.pose.shape,
    )

detector.close()

print("\nDone.")