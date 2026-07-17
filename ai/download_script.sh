#!/bin/bash

set -e

BASE_URL="https://zenodo.org/api/records/4010759"

echo "Fetching metadata..."

response=$(curl -s "$BASE_URL")

echo "$response" | jq -r '.files[] | "\(.links.self) \(.key)"' | while read -r file_url file_name
do
    echo "Downloading $file_name ..."
    curl -L "$file_url" -o "$file_name"
done

echo "Download complete."

for file in *.zip
do
    echo "Extracting $file ..."
    unzip -q "$file" -d "${file%.zip}"
done

echo "All files extracted."
