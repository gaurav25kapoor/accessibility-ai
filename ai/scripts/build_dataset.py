import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "dataset" / "raw" / "WLASL_v0.3.json"

OUTPUT_DIR = ROOT / "dataset"

PROCESSED_DIR = OUTPUT_DIR / "processed"
LABELS_DIR = OUTPUT_DIR / "labels"
METADATA_DIR = OUTPUT_DIR / "metadata"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
LABELS_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SIGNS = 120
MIN_VIDEOS = 20

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

filtered = [
    sign
    for sign in data
    if len(sign["instances"]) >= MIN_VIDEOS
]

filtered.sort(
    key=lambda x: len(x["instances"]),
    reverse=True
)

selected = filtered[:TARGET_SIGNS]

labels = {}
statistics = []

for idx, sign in enumerate(selected):

    labels[idx] = sign["gloss"]

    statistics.append({
        "id": idx,
        "gloss": sign["gloss"],
        "videos": len(sign["instances"])
    })

with open(
    LABELS_DIR / "labels.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(labels, f, indent=4)

with open(
    PROCESSED_DIR / "filtered_metadata.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(selected, f, indent=4)

with open(
    METADATA_DIR / "statistics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(statistics, f, indent=4)

print("=" * 60)
print("Dataset Builder")
print("=" * 60)
print(f"Original Signs : {len(data)}")
print(f"Filtered Signs : {len(filtered)}")
print(f"Selected Signs : {len(selected)}")
print()
print("Top 20 Selected:\n")

for s in statistics[:20]:
    print(f"{s['id']:3}  {s['gloss']:<25} {s['videos']}")

print("\nGenerated:")
print("- labels.json")
print("- filtered_metadata.json")
print("- statistics.json")