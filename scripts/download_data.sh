#!/usr/bin/env bash
# Download the Sen1Floods11 v1.1 hand-labeled subset used in this project:
#   - S1Hand: Sentinel-1 chips (VV, VH in dB)
#   - LabelHand: hand-labeled water masks
#   - splits/flood_handlabeled: official train / valid / test / bolivia lists

set -euo pipefail

BUCKET="gs://sen1floods11/v1.1"
DEST="data/sen1floods11/v1.1"

for folder in S1Hand LabelHand S1OtsuLabelHand; do
  mkdir -p "$DEST/data/flood_events/HandLabeled/$folder"
  gsutil -m rsync -r "$BUCKET/data/flood_events/HandLabeled/$folder" \
                     "$DEST/data/flood_events/HandLabeled/$folder"
done

mkdir -p "$DEST/splits/flood_handlabeled"
gsutil -m rsync -r "$BUCKET/splits/flood_handlabeled" "$DEST/splits/flood_handlabeled"

echo "Download finished."