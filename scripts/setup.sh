#!/usr/bin/env bash
# Shared setup for run_app.sh and run_on_folder.sh (Linux / Jetson), sourced from the project root.
# Creates the Python environment once (outside the project folder), installs the packages, downloads YOLOE-26m.
# Sets PY to the environment's python; returns non-zero on any failure.
VENV="${YOLOESEG_VENV:-$HOME/.venvs/yoloe-segment}"
# Jetson: reuse an existing CUDA PyTorch instead of installing another ~5.6 GB copy (set to "" to install torch)
TORCH_FROM="${YOLOESEG_TORCH_FROM-$HOME/visionfeed/venv/lib/python3.12/site-packages}"
HERE="$(pwd)"
if [ ! -x "$VENV/bin/python" ]; then
    echo "[setup] Creating the Python environment in $VENV ..."
    python3 -m venv --system-site-packages "$VENV" || return 1
    "$VENV/bin/pip" install -q --no-cache-dir -U pip || return 1
fi
SP=$("$VENV/bin/python" -c "import site; print(site.getsitepackages()[0])") || return 1
echo "$HERE/src" > "$SP/yoloeseg_src.pth"                       # the app's own code, no build step
if [ -n "$TORCH_FROM" ] && [ -d "$TORCH_FROM/torch" ] && [ ! -f "$SP/zz_torch_from.pth" ]; then
    echo "$TORCH_FROM" > "$SP/zz_torch_from.pth"                # appended after the env's own packages
    echo "[setup] Using PyTorch from $TORCH_FROM"
fi
if ! "$VENV/bin/python" -c "import torch" 2>/dev/null; then
    echo "[setup] Installing PyTorch (CUDA 13.2 build for JetPack 7) ..."
    "$VENV/bin/pip" install --no-cache-dir "numpy<2" torch==2.15.0 torchvision==0.29.2 \
        --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple || return 1
fi
if ! "$VENV/bin/python" -c "import ultralytics, gradio" 2>/dev/null; then
    echo "[setup] Installing the packages ..."
    "$VENV/bin/pip" install -q --no-cache-dir -c scripts/constraints.txt -r scripts/requirements-jetson.txt || return 1
    # ultralytics without its opencv-python (GUI build, needs numpy 2): opencv-python-headless is used
    "$VENV/bin/pip" install -q --no-cache-dir --no-deps "ultralytics==8.4.225" || return 1
fi
if [ ! -f "$VENV/.models_ok" ]; then
    echo "[setup] Downloading YOLOE-26m (~90 MB) - first run only ..."
    "$VENV/bin/python" scripts/download_models.py || return 1
    touch "$VENV/.models_ok"
fi
PY="$VENV/bin/python"
