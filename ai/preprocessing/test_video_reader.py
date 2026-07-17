from pathlib import Path

from video_reader import VideoReader


VIDEO = VIDEO = Path("dataset/raw/videos/example.mp4") 

reader = VideoReader()

info = reader.info(VIDEO)

print()

print("Video Information")
print("----------------------")

print(info)

frames = reader.read(VIDEO)

print()

print("Frames:", len(frames))

sampled = reader.sample(frames)

print("Sampled:", len(sampled))

print()

print("Done.")