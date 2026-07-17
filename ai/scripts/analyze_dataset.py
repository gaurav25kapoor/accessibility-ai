import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

METADATA_FILE = ROOT / "dataset" / "raw" / "WLASL_v0.3.json"

print("=" * 70)
print("Loading WLASL Dataset...")
print("=" * 70)

with open(METADATA_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"\nTotal Signs: {len(data)}\n")

total_videos = 0

statistics = []

for sign in data:

    gloss = sign["gloss"]

    instances = sign["instances"]

    count = len(instances)

    total_videos += count

    statistics.append({
        "gloss": gloss,
        "videos": count
    })

statistics.sort(key=lambda x: x["videos"], reverse=True)

print(f"Total Videos: {total_videos}\n")

print("=" * 70)
print("TOP 30 MOST FREQUENT SIGNS")
print("=" * 70)

for item in statistics[:30]:
    print(f"{item['gloss']:<25} {item['videos']}")

print("\nDone.")