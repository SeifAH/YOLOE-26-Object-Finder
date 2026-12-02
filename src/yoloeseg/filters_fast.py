"""Same result as filters.find_objects (the ORIGINAL Owl-Segment-only filter, kept unchanged in filters.py), but
each mask is only looked at inside its bounding box. On an 11-megapixel belt image with ~50 raw masks this
takes ~0.3 s instead of ~3.4 s. tests: scripts/check_fast.py compares both on real images (must be identical).
"""
from __future__ import annotations

import numpy as np

from .filters import _inside


def find_objects(
    masks: np.ndarray,
    scores: np.ndarray,
    min_area_frac: float = 0.002,
    max_area_frac: float = 0.25,
    max_overlap: float = 0.5,
    max_span_frac: float = 0.85,
    part_inside: float = 0.9,
    part_score_ratio: float = 0.4,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Return [(mask, xyxy_box, score)] exactly like filters.find_objects (see its docstring for the rules)."""
    if len(masks) == 0:
        return []
    n, h, w = masks.shape
    img_area = h * w
    rows_any = masks.any(axis=2)          # (n, h)
    cols_any = masks.any(axis=1)          # (n, w)
    claimed = np.zeros((h, w), dtype=bool)
    out = []
    for i in np.argsort(-scores):
        ys_nz, xs_nz = np.flatnonzero(rows_any[i]), np.flatnonzero(cols_any[i])
        if ys_nz.size == 0:               # empty mask: the original skips it on the area test (0 < min area)
            continue
        y0, y1, x0, x1 = ys_nz[0], ys_nz[-1] + 1, xs_nz[0], xs_nz[-1] + 1
        crop = masks[i, y0:y1, x0:x1]
        a = crop.sum()
        if a < min_area_frac * img_area or a > max_area_frac * img_area:
            continue
        if (x1 - 1) - x0 > max_span_frac * w or (y1 - 1) - y0 > max_span_frac * h:
            continue
        if (crop & claimed[y0:y1, x0:x1]).sum() / a > max_overlap:
            continue
        box = np.array([x0, y0, x1, y1], np.float32)
        if any(_inside(box, kept_box) >= part_inside and scores[i] < part_score_ratio * kept_score
               for _, kept_box, kept_score in out):
            continue
        out.append((masks[i], box, float(scores[i])))
        claimed[y0:y1, x0:x1] |= crop
    return out
