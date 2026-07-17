from mediapipe_loader import load_models

print("=" * 60)
print("Loading MediaPipe Models")
print("=" * 60)

hand, pose = load_models()

print()

print("✅ HandLandmarker Loaded")
print("✅ PoseLandmarker Loaded")

print()

print(type(hand))
print(type(pose))