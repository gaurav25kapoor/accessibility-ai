from pathlib import Path

from video_reader import VideoReader
from hand_detector import HandDetector

ROOT = Path(__file__).resolve().parent.parent

VIDEO = ROOT / "dataset/raw/videos/example.mp4"

reader = VideoReader()

frames = reader.sample(reader.read(VIDEO))

detector = HandDetector()

print("=" * 60)
print("Testing Hand Detector")
print("=" * 60)

for i, frame in enumerate(frames):

    result = detector.detect(frame)

    print(
        f"Frame {i+1:02d}",
        "|",
        "Detected" if result.detected else "Not Detected",
        "| Left:", result.left.shape,
        "| Right:", result.right.shape,
    )

print("\n✅ Test Complete")