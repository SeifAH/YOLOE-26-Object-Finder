"""Check that the fast filter + drawing give exactly the original's result on real images.
    python scripts/check_fast.py IMAGE [IMAGE ...]"""
import sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, str(__import__("pathlib").Path.home() / "seifah" / "owl-segment-only" / "src"))
from owlseg.visualize import draw as draw_orig                 # the original drawing (needs the original repo)
from yoloeseg.engine import YoloeSeg
from yoloeseg.filters import find_objects as find_orig
from yoloeseg.filters_fast import find_objects as find_fast
from yoloeseg.visualize import draw as draw_fast
Image.MAX_IMAGE_PIXELS = None
eng = YoloeSeg()
ok = True
for p in sys.argv[1:]:
    img = Image.open(p).convert("RGB")
    masks, scores, _ = eng.run(img, 0.1)
    for kw in ({}, {"min_area_frac": 0.0005}, {"max_overlap": 0.2}):
        t = time.perf_counter(); a = find_orig(masks, scores, **kw); ta = time.perf_counter() - t
        t = time.perf_counter(); b = find_fast(masks, scores, **kw); tb = time.perf_counter() - t
        same = len(a) == len(b) and all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and x[2] == y[2]
                                        for x, y in zip(a, b))
        ok &= same
        print(f"{p.split('/')[-1]} {kw}: filter {len(a)} objects, identical={same}, {ta:.2f} s -> {tb:.2f} s")
    objs = [{"id": i + 1, "score": round(s, 4), "box": [float(v) for v in bx], "mask_area": int(m.sum())}
            for i, (m, bx, s) in enumerate(a)]
    km = np.stack([m for m, _, _ in a]) if a else None
    t = time.perf_counter(); da = np.asarray(draw_orig(img, objs, km)); ta = time.perf_counter() - t
    t = time.perf_counter(); db = np.asarray(draw_fast(img, objs, km)); tb = time.perf_counter() - t
    same = np.array_equal(da, db)
    ok &= same
    print(f"{p.split('/')[-1]}: drawing identical={same}, {ta:.2f} s -> {tb:.2f} s")
print("ALL IDENTICAL" if ok else "DIFFERENCES FOUND")
sys.exit(0 if ok else 1)
