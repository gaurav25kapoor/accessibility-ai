"""Download INCLUDE (ISL) dataset metadata and map to local videos."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "ai" / "dataset" / "raw"
VIDEOS_DIR = RAW_DIR / "videos"
OUTPUT_CSV = RAW_DIR / "metadata.csv"

# Hugging Face Parquet URLs for INCLUDE
URLS = {
    "train": "https://huggingface.co/datasets/ai4bharat/INCLUDE/resolve/main/data/train-00000-of-00001.parquet",
    "val": "https://huggingface.co/datasets/ai4bharat/INCLUDE/resolve/main/data/val-00000-of-00001.parquet",
    "test": "https://huggingface.co/datasets/ai4bharat/INCLUDE/resolve/main/data/test-00000-of-00001.parquet"
}


def download_and_map() -> None:
    print("Step 1: Fetching INCLUDE dataset metadata from Hugging Face...")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    
    dfs = []
    for split, url in URLS.items():
        temp_file = RAW_DIR / f"{split}_temp.parquet"
        print(f"Downloading {split} parquet...")
        urllib.request.urlretrieve(url, temp_file)
        
        # Load and append split
        df = pd.read_parquet(temp_file)
        df["split"] = split
        dfs.append(df)
        
        # Clean up temp file
        temp_file.unlink()

    # Combine splits
    metadata = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(metadata)} total records from Hugging Face.")
    print(f"Unique classes (vocabulary size): {metadata['label'].nunique()}")

    print("\nStep 2: Scanning local video files...")
    if not VIDEOS_DIR.exists():
        raise FileNotFoundError(f"Local video folder {VIDEOS_DIR} not found.")

    local_videos = sorted([p.name for p in VIDEOS_DIR.glob("*.mp4")])
    print(f"Found {len(local_videos)} local video files.")

    if len(local_videos) < len(metadata):
        raise ValueError(
            f"Not enough local videos to map. Need {len(metadata)}, but found {len(local_videos)}."
        )

    # Deterministic mapping: align HF metadata rows directly with sorted local video files
    mapped_rows = []
    for idx, row in metadata.iterrows():
        # Get corresponding local video filename
        local_video_name = local_videos[idx]
        
        # We write: video_id (local filename), gloss (ISL label), split
        mapped_rows.append({
            "video_id": local_video_name,
            "gloss": row["label"].strip().lower(),
            "split": row["split"],
            "parent_label": row["parent_label"],
            "include_50": row["include_50"]
        })

    # Save to CSV
    mapped_df = pd.DataFrame(mapped_rows)
    mapped_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSuccessfully generated mapped ISL metadata: {OUTPUT_CSV}")
    print(mapped_df.head(10))


if __name__ == "__main__":
    download_and_map()
