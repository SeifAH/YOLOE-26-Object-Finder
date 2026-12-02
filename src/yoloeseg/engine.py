"""YOLOE-26m prompt-free: one pass finds every object and outlines it (boxes + masks), no prompt, no class list.

Replaces Owl-Segment-only's two models (OWLv2 objectness boxes -> SAM one mask per box) with a single real-time
open-vocabulary segmenter. In prompt-free mode YOLOE also names each object from a built-in 4,585-word
vocabulary; the name is kept as a "type guess" (it is often wrong on belt waste, see docs/HOW_IT_WORKS.md).

Device: CUDA (fp16) when available, else CPU (fp32). Override: YOLOESEG_DEVICE=cpu, YOLOESEG_HALF=0.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .models import MODELS_DIR, YOLOE_MODEL

os.environ.setdefault("YOLO_AUTOINSTALL", "False")   # never let Ultralytics pip-install anything at runtime
os.environ.setdefault("YOLO_VERBOSE", "False")


def models_dir() -> Path:
    return Path(os.environ.get("YOLOESEG_MODELS", MODELS_DIR))


def model_ready() -> bool:
    return (models_dir() / YOLOE_MODEL).exists()


def input_size(w: int, h: int, requested: int) -> int:
    """Model input size (long side, multiple of 32). 0 = auto: the image's long side, capped to 1376 px.
    1376 px covers a 1.5 m belt image (5447 lines) at ~1.1 mm per pixel, the resolution tested against Owl-SAM
    (analysis scale 0.25)."""
    size = max(requested or min(max(w, h), 1376), 320)
    return int(math.ceil(size / 32) * 32)


class YoloeSeg:
    def __init__(self, on_status=None):
        import torch
        from ultralytics import YOLOE
        say = on_status or (lambda msg: None)
        d = models_dir()
        d.mkdir(parents=True, exist_ok=True)
        if not model_ready():
            say(f"Downloading {YOLOE_MODEL} (~90 MB, first run only)...")
        cwd = os.getcwd()
        os.chdir(d)                                 # Ultralytics downloads missing weights into the working folder
        try:
            self.model = YOLOE(YOLOE_MODEL)
        finally:
            os.chdir(cwd)
        cuda = torch.cuda.is_available() and os.environ.get("YOLOESEG_DEVICE", "").lower() != "cpu"
        self.device = 0 if cuda else "cpu"
        self.half = cuda and os.environ.get("YOLOESEG_HALF", "1") != "0"
        self.backend = (f"YOLOE-26m-seg-pf on {torch.cuda.get_device_name(0)} (CUDA, fp16)" if self.half else
                        f"YOLOE-26m-seg-pf on {'CUDA, fp32' if cuda else 'CPU, fp32'}")

    def run(self, image: Image.Image, min_conf: float, size: int = 0, report=None,
            timings: dict | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Return masks (n, h, w) bool at full image size, scores (n,), type guesses (n,)."""
        timings = {} if timings is None else timings
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        imgsz = input_size(w, h, size)
        if report:
            report("find", 0.0)
        t = time.perf_counter()
        r = self.model.predict(rgb[:, :, ::-1].copy(), imgsz=imgsz, conf=min_conf, iou=0.7, half=self.half,
                               retina_masks=True, device=self.device, max_det=300, verbose=False)[0]
        timings["yoloe"] = time.perf_counter() - t
        timings["input_px"] = imgsz
        if r.masks is None or len(r.boxes) == 0:
            return np.zeros((0, h, w), bool), np.zeros(0, np.float32), []
        masks = (r.masks.data > 0.5).cpu().numpy()          # threshold on the GPU: 4x less data to copy
        scores = r.boxes.conf.cpu().numpy().astype(np.float32)
        names = [r.names[int(c)] for c in r.boxes.cls.cpu().numpy()]
        return masks, scores, names
