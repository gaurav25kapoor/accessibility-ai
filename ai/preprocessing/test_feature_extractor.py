from pathlib import Path

from feature_extractor import FeatureExtractor
from hand_detector import HandDetector
from pose_detector import PoseDetector
from video_reader import VideoReader

ROOT = Path(__file__).resolve().parent.parent

VIDEO = ROOT / "dataset/raw/videos/example.mp4"

reader = VideoReader()

frames = reader.sample(reader.read(VIDEO))

hand_detector = HandDetector()

pose_detector = PoseDetector()

extractor = FeatureExtractor()

print("=" * 60)
print("Testing Feature Extractor")
print("=" * 60)

for i, frame in enumerate(frames):

    hand = hand_detector.detect(frame)

    pose = pose_detector.detect(frame)

    feature = extractor.extract(hand, pose)

    print(

        f"Frame {i+1:02d}",

        "|",

        feature.feature.shape,

        "|",

        feature.success,

    )

print()

print("Expected Feature Size:", 258)