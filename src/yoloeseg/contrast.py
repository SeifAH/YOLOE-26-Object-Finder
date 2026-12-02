"""Contrast check: does an object actually stand out from what lies around it?

YOLOE sometimes reports flat patches of the background as objects, e.g. a slightly darker, worn rectangle of the
conveyor belt (about 2 grey levels darker than the belt, soft edges) that comes round with every belt revolution.
Real objects differ from their surroundings, even flat black plastic pieces without print, which are a few grey
levels darker than the belt but over most of their area.

For each object: the surroundings are a ring around its mask (width 15 % of the object's larger side, at least
20 px), without any other object's pixels; their median colour is the local background. contrast = fraction of
the object's pixels whose colour differs from that background by more than LEVEL = 8 grey levels (max over R, G, B).

Measured on two belt recordings (30 Nov: 10 images; 23 Nov: 2 images with flat black pieces; 92 detections):
the belt patch 0.3-1.6 % (all 5 detections), real objects 24.6 % (a flat black plastic piece) to 99 %.
Objects below min_contrast (default 6 %) are dropped.
(A first version counted pixels > 20 levels off with a 1 % minimum; it also dropped flat black pieces: 0.0-0.1 %.)
"""
from __future__ import annotations

import cv2
import numpy as np

LEVEL = 8           # grey levels (0-255) a pixel must differ from the local background to count as contrast
STEP = 4            # sample every 4th pixel in x and y (objects of at least 32 px; smaller ones use every pixel)


def contrast(rgb: np.ndarray, mask: np.ndarray, box, others: np.ndarray | None) -> float:
    """Fraction of mask pixels differing by > LEVEL from the median colour of a ring around the mask.
    rgb: (h, w, 3) uint8 full image; mask: (h, w) bool; box: x0, y0, x1, y1; others: (h, w) bool of all objects."""
    h, w = mask.shape
    x0, y0, x1, y1 = (int(v) for v in box)
    r = max(20, int(0.15 * max(x1 - x0, y1 - y0)))
    Y0, Y1, X0, X1 = max(0, y0 - r), min(h, y1 + r), max(0, x0 - r), min(w, x1 + r)
    # every STEP-th pixel (exact pixel values, no interpolation): the decision has a wide margin (belt patch <= 1.6 %,
    # real objects >= 24.6 %), so a 16x smaller sample gives the same answer much faster
    st = STEP if min(x1 - x0, y1 - y0) >= 8 * STEP else 1
    m = mask[Y0:Y1:st, X0:X1:st]
    if not m.any():
        return 0.0
    rs = max(1, r // st)
    ring = cv2.dilate(m.astype(np.uint8), np.ones((2 * rs + 1, 2 * rs + 1), np.uint8)).astype(bool) & ~m
    if others is not None:
        ring &= ~others[Y0:Y1:st, X0:X1:st]
    sub = rgb[Y0:Y1:st, X0:X1:st]
    if ring.sum() < max(4, 50 // (st * st)):   # surrounded by other objects: no belt to compare with -> keep
        return 1.0
    bg = np.median(sub[ring], axis=0).astype(np.int16)
    d = np.abs(sub[m].astype(np.int16) - bg).max(axis=1)
    return float((d > LEVEL).mean())


def keep_contrasting(image_rgb: np.ndarray, found: list, min_contrast: float) -> tuple[list, list[float]]:
    """found: [(mask, box, score)] from find_objects. Returns (kept found, contrast of each kept object)."""
    if not found:
        return found, []
    union = np.zeros(found[0][0].shape, bool)
    for m, box, _ in found:                       # OR each mask only inside its bounding box
        bx0, by0, bx1, by1 = (int(v) for v in box)
        union[by0:by1, bx0:bx1] |= m[by0:by1, bx0:bx1]
    kept, values = [], []
    for m, box, sc in found:
        c = contrast(image_rgb, m, box, union)       # the ring already excludes the object's own pixels
        if c >= min_contrast:
            kept.append((m, box, sc))
            values.append(c)
    return kept, values
