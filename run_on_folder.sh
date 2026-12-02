#!/usr/bin/env bash
# Process every image in a folder:  ./run_on_folder.sh <folder> [--conf 0.1] [--size 0] [--hq] [--min-contrast 6]
# Results (annotated images + summary.csv + objects.csv) go to outputs/batch_<timestamp>.
cd "$(dirname "$0")"
FOLDER="$1"; shift || true
if [ -z "$FOLDER" ]; then read -rp "Folder: " FOLDER; fi
[ -d "$FOLDER" ] || { echo "Folder not found: $FOLDER"; exit 1; }
source scripts/setup.sh || { echo "Setup failed - see the messages above."; exit 1; }
"$PY" scripts/batch.py "$FOLDER" "$@"
