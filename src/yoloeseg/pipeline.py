"""YOLOE-26m object finder: numbered objects with outlines, no prompt, no class list.

CLI:  python -m yoloeseg.pipeline path/to/image.jpg [--conf 0.1] [--size 0]
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .contrast import keep_contrasting
from .filters_fast import find_objects   # = filters.find_objects (original), computed per bounding box
from .visualize import draw

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
Image.MAX_IMAGE_PIXELS = None      # belt images (e.g. 2048 x 11904) exceed PIL's default safety limit
PNG_LEVEL = 1                      # lossless; level 1 saves an 11-megapixel PNG in ~1.3 s instead of ~10 s (+15 % size)


@dataclass
class Settings:
    min_conf: float = 0.1          # YOLOE confidence threshold; lower finds more, and more junk
    min_area: float = 0.002        # fraction of the image
    max_area: float = 0.25         # fraction of the image; larger regions count as background
    max_overlap: float = 0.5       # skip a mask lying this much on objects already kept (duplicates, parts)
    size: int = 0                  # model input size (long side px); 0 = auto (image long side, max 1376)
    label_style: str = "auto"      # auto | full | number | none (numbers on the highlighted objects)
    min_contrast: float = 0.06     # drop objects with < 6 % of pixels > 8 levels off their surroundings (flat
                                   # belt patches); 0 = off. See contrast.py
    preview_px: int = 1600         # long side of the drawn/displayed image; 0 = full size. Counting is unaffected:
                                   # the filter always runs on full-resolution masks; JSON is in full-size pixels


@dataclass
class Result:
    annotated: Image.Image         # every object highlighted (preview size unless high quality was requested)
    objects: list[dict]            # boxes / areas in full-size image pixels
    timings: dict[str, float]
    image: Image.Image             # displayed image (preview size), for redrawing with a different selection
    masks: np.ndarray | None       # (n, h, w) bool at display size, one per object, same order as objects
    view_objects: list[dict] | None = None   # objects with boxes scaled to the displayed image
    image_full: Image.Image | None = None    # full-size input
    masks_full: np.ndarray | None = None     # full-size masks
    scale: float = 1.0                       # displayed size / full size
    stem: str = ""

    @property
    def is_preview(self) -> bool:
        return self.scale < 1.0

    def to_json(self) -> dict:
        return {"total": len(self.objects), "timings_s": self.timings, "model": "yoloe-26m-seg-pf",
                "image_size": list(self.image_full.size) if self.image_full else list(self.image.size),
                "objects": self.objects}

    def save(self, stem: str, out_dir: Path = OUTPUT_DIR) -> tuple[Path, Path]:
        """Preview: annotated JPEG at preview size (fast); full size: annotated PNG. JSON always full-size pixels."""
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{stem}_{datetime.now():%Y%m%d-%H%M%S}"
        self.stem = tag
        js = out_dir / f"{tag}.json"
        if self.is_preview:
            img = out_dir / f"{tag}_annotated_preview.jpg"
            self.annotated.save(img, quality=90)
        else:
            img = out_dir / f"{tag}_annotated.png"
            self.annotated.save(img, compress_level=PNG_LEVEL)
        js.write_text(json.dumps(self.to_json(), indent=2), encoding="utf-8")
        return img, js

    def high_quality(self, label_style: str = "auto", out_dir: Path = OUTPUT_DIR) -> tuple[Image.Image, Path, float]:
        """Draw every object on the full-size image and save it as PNG (only when asked for). Returns
        (annotated full-size image, saved path, seconds)."""
        t = time.perf_counter()
        full = draw(self.image_full, self.objects, self.masks_full, label_style=label_style)
        out_dir.mkdir(parents=True, exist_ok=True)
        png = out_dir / f"{self.stem or 'image'}_annotated.png"
        full.save(png, compress_level=PNG_LEVEL)
        return full, png, time.perf_counter() - t


def _shrink(masks: np.ndarray, size: tuple[int, int], f: float) -> np.ndarray:
    """Full-size masks -> display size (w, h). Each mask is resized only inside its bounding box (INTER_AREA,
    > 50 %), so this is fast on 11-megapixel belt images. Display only; never used for counting."""
    import cv2
    w2, h2 = size
    out = np.zeros((len(masks), h2, w2), bool)
    for k, m in enumerate(masks):
        rows, cols = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
        if rows.size == 0:
            continue
        y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        ry0, rx0 = int(y0 * f), int(x0 * f)
        ry1, rx1 = min(max(int(math.ceil(y1 * f)), ry0 + 1), h2), min(max(int(math.ceil(x1 * f)), rx0 + 1), w2)
        crop = m[y0:y1, x0:x1].astype(np.uint8) * 255
        out[k, ry0:ry1, rx0:rx1] = cv2.resize(crop, (rx1 - rx0, ry1 - ry0), interpolation=cv2.INTER_AREA) > 127
    return out


class _Progress:
    """Maps the pipeline's stages onto one 0..1 progress bar (same as Owl-Segment-only).

    Each stage gets a slice proportional to its typical run time. During long single steps (model loading,
    inference) a ticker creeps the bar forward so it never looks frozen; it never moves backwards.
    callback(fraction, description) is e.g. a Gradio progress object; None disables reporting.
    """

    def __init__(self, callback, weights: dict[str, float]):
        self.callback = callback
        self.weights = weights
        total = sum(weights.values()) or 1.0
        self.spans, acc = {}, 0.0
        for stage, weight in weights.items():
            self.spans[stage] = (acc / total, (acc + weight) / total)
            acc += weight
        self._lock = threading.Lock()
        self._last = 0.0
        self._tick_id = 0

    def __call__(self, stage: str, desc: str, frac: float = 0.0, *, _tick: int | None = None) -> None:
        if self.callback is None or stage not in self.spans:
            return
        with self._lock:
            if _tick is None:
                self._tick_id += 1  # any real update stops the running ticker
                if frac < 1.0:
                    self._start_ticker(stage, desc, frac)
            elif _tick != self._tick_id:
                return
            a, b = self.spans[stage]
            value = max(min(a + (b - a) * frac, 1.0), self._last)
            self._last = value
            self.callback(value, desc)

    def _start_ticker(self, stage: str, desc: str, frac: float) -> None:
        tick, expected = self._tick_id, max(self.weights.get(stage, 1), 1)

        def run():
            t0 = time.perf_counter()
            while True:
                time.sleep(0.5)
                if tick != self._tick_id:
                    return
                eased = 0.9 * (1 - math.exp(-(time.perf_counter() - t0) / expected))
                self(stage, desc, frac + (1 - frac) * eased, _tick=tick)

        threading.Thread(target=run, daemon=True).start()

    def stop(self) -> None:
        with self._lock:
            self._tick_id += 1


class YoloePipeline:
    """Loads the model on first use and keeps it in memory."""

    def __init__(self):
        self._engine = None

    def engine(self, on_status=None):
        if self._engine is None:
            from .engine import YoloeSeg
            self._engine = YoloeSeg(on_status=on_status)
            print(f"[yoloeseg] backend: {self._engine.backend}")
        return self._engine

    def run(self, image: Image.Image, s: Settings, progress=None) -> Result:
        """progress: optional callback(fraction 0..1, description), e.g. a gradio.Progress."""
        from .engine import model_ready
        # weights = typical seconds per stage on the Jetson AGX Orin (30 W mode)
        load = 0 if self._engine is not None else (8 if model_ready() else 30)
        report = _Progress(progress, {k: v for k, v in {"load": load, "find": 1, "filter": 1}.items() if v})
        try:
            return self._run(image, s, report)
        finally:
            report.stop()

    def _run(self, image: Image.Image, s: Settings, report: _Progress) -> Result:
        image = ImageOps.exif_transpose(image).convert("RGB")
        h = image.height
        timings: dict[str, float] = {}
        t_start = time.perf_counter()
        if self._engine is None:
            report("load", "Loading YOLOE-26m (first run only)...")
            t = time.perf_counter()
            self.engine(on_status=lambda msg: report("load", msg))
            timings["load"] = time.perf_counter() - t

        def on_step(stage, frac):
            report(stage, "Step 1/2 · YOLOE: finding and outlining objects...", frac)

        masks, scores, names = self._engine.run(image, s.min_conf, s.size, report=on_step, timings=timings)

        report("filter", "Step 2/2 · Removing background, duplicates and flat patches, drawing...")
        t = time.perf_counter()
        # the ORIGINAL Owl-Segment-only filter rules (identical output, see filters_fast.py); type guess per mask
        found = find_objects(masks, scores, s.min_area, s.max_area, s.max_overlap)
        timings["filter"] = time.perf_counter() - t
        t = time.perf_counter()
        contrast_of = {}
        if s.min_contrast > 0:          # drop flat background patches that do not stand out (contrast.py)
            n_before = len(found)
            found, values = keep_contrasting(np.asarray(image), found, s.min_contrast)
            contrast_of = {id(m): c for (m, _, _), c in zip(found, values)}
            timings["dropped_low_contrast"] = n_before - len(found)
        timings["contrast"] = time.perf_counter() - t
        t = time.perf_counter()
        # find_objects returns masks[i] views: map each back to its type guess by the view's data address
        name_of = {masks[i].__array_interface__["data"][0]: n for i, n in enumerate(names)}
        band = max(h // 12, 1)  # reading order: row bands top-to-bottom, then left-to-right
        found.sort(key=lambda f: (int(f[1][1]) // band, float(f[1][0])))
        objects = [
            {"id": i + 1, "score": round(min(sc, 1.0), 4), "box": [round(float(v), 1) for v in box],
             "mask_area": int(m.sum()), "type_guess": name_of.get(m.__array_interface__["data"][0], ""),
             "contrast": round(contrast_of[id(m)], 3) if id(m) in contrast_of else None}
            for i, (m, box, sc) in enumerate(found)
        ]
        kept = np.stack([m for m, _, _ in found]) if found else None
        timings["filter"] += time.perf_counter() - t

        t = time.perf_counter()
        long = max(image.size)
        f = s.preview_px / long if s.preview_px and long > s.preview_px else 1.0
        if f < 1.0:                    # draw at preview size (display only; objects/JSON stay full-size)
            size = (max(1, round(image.width * f)), max(1, round(image.height * f)))
            view_img = image.resize(size, Image.BILINEAR)
            view_masks = _shrink(kept, size, f) if kept is not None else None
            view_objs = [{**o, "box": [round(v * f, 1) for v in o["box"]]} for o in objects]
        else:
            view_img, view_masks, view_objs = image, kept, objects
        annotated = draw(view_img, view_objs, view_masks, label_style=s.label_style)
        timings["draw"] = time.perf_counter() - t
        timings = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in timings.items()}
        timings["total"] = round(time.perf_counter() - t_start, 2)
        return Result(annotated, objects, timings, view_img, view_masks, view_objects=view_objs,
                      image_full=image, masks_full=kept, scale=f)


def main() -> None:
    ap = argparse.ArgumentParser(description="YOLOE-26m object finder (no prompt, no labels)")
    ap.add_argument("image", type=Path)
    ap.add_argument("--conf", type=float, default=0.1, help="YOLOE confidence threshold")
    ap.add_argument("--size", type=int, default=0, help="model input size, long side px (0 = auto)")
    ap.add_argument("--hq", action="store_true", help="draw the annotated image at full size (PNG)")
    ap.add_argument("--min-contrast", type=float, default=6.0, help="min contrast to surroundings in %% (0 = off)")
    args = ap.parse_args()
    res = YoloePipeline().run(Image.open(args.image), Settings(min_conf=args.conf, size=args.size,
                                                               preview_px=0 if args.hq else Settings.preview_px,
                                                               min_contrast=args.min_contrast / 100))
    png, js = res.save(args.image.stem)
    print(f"Objects : {len(res.objects)}")
    print("Timings :", res.timings)
    print("Saved   :", png, "\n         ", js)


if __name__ == "__main__":
    main()
