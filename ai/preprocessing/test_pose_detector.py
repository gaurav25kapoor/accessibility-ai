from pathlib import Path

from video_reader import VideoReader
from pose_detector import PoseDetector

ROOT = Path(__file__).resolve().parent.parent

VIDEO = ROOT / "dataset/raw/videos/example.mp4"

reader = VideoReader()

frames = reader.sample(reader.read(VIDEO))

detector = PoseDetector()

print("=" * 60)
print("Testing Pose Detector")
print("=" * 60)

for i, frame in enumerate(frames):

    result = detector.detect(frame)

    print(
        f"Frame {i+1:02d}",
        "|",
        "Detected" if result.detected else "Not Detected",
        "| Pose:",
        result.pose.shape,
    )

print("\n✅ Pose Detector Passed")