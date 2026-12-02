#!/usr/bin/env bash
# Start the YOLOE-26 Object Finder web app (Linux / Jetson). First run: creates the environment and downloads
# the model; later runs start in a few seconds and work offline.
cd "$(dirname "$0")"
source scripts/setup.sh || { echo "Setup failed - see the messages above."; exit 1; }
echo
echo "Starting the app at http://127.0.0.1:${YOLOESEG_PORT:-7863} - keep this window open; Ctrl+C stops it."
echo
exec "$PY" app.py
