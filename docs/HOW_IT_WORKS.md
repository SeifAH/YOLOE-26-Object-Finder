# How it works

## 1. Why YOLOE instead of OWLv2 → SAM

Owl-Segment-only uses two large models: OWLv2 finds a box around everything that looks like a whole object, then SAM outlines the object in each box. Both are vision transformers at ~1000 px; on the Jetson AGX Orin this takes ~3.2 s per 1024 px tile (fp32, tuned).

**YOLOE** (Real-Time Seeing Anything, THU-MIG; YOLOE-26 = its version on the YOLO26 architecture, 2026) is a real-time open-vocabulary detector and segmenter. In **prompt-free** mode it needs no class names: it finds every object it recognises and returns, in one pass, a box, a mask and a name from a built-in vocabulary of 4,585 words. The medium model has ~36 M parameters (OWLv2 + SAM: ~250 M).

## 2. One pass

1. The image is letterboxed to the model input size: long side = image long side, max 1376 px (setting *Model input size*), short side padded only to a multiple of 32. A 1.5 m belt image (2048 × 5447) becomes 1376 × 544: ~1.1 mm per pixel.
2. YOLOE-26m-seg-pf (fp16 on CUDA, fp32 on CPU) returns up to 300 detections with confidence ≥ 0.1: box, mask (prototype masks, upsampled to full resolution), name.
3. NMS at IoU 0.7 inside the model's post-processing (YOLO26 is mostly NMS-free).

Score of an object = YOLOE's confidence.

## 3. Filters (identical to Owl-Segment-only)

`filters.py` is Owl-Segment-only's file, unchanged. Masks are visited best score first; a mask is dropped when it is:
- smaller than 0.2 % or larger than 25 % of the image,
- wider or taller than 85 % of the image (belt, floor),
- more than 50 % on top of objects already kept (a second detection of the same object, or a part of it),
- a part: its box lies ≥ 90 % inside a kept object's box and its score is < 0.4 × that object's score.

The app uses `filters_fast.py`, which applies the same rules but looks at each mask only inside its bounding box. `scripts/check_fast.py` checks on real images that both return exactly the same objects (and that the faster drawing gives the identical image). On a 1.5 m belt image: filter 3.4 → 0.2 s, drawing 3.3 → 0.5 s.

Objects are numbered in reading order (row bands top to bottom, then left to right).

## 3a. Contrast check (`contrast.py`)

On the 30 Nov recording YOLOE reported a flat patch of the belt as an object: a slightly darker, worn rectangle (~130 × 60 mm, only ~2–3 grey levels darker than the belt, soft edges) that passes the camera on every belt revolution, so almost every empty image got one false object (images 2, 3, 4 and 10, scores 0.27–0.57). Real objects stand out from the belt around them: brighter, coloured, printed, or with highlights and edges, even black bottles.

For every object kept by the filters: the surroundings are a ring around its mask (15 % of the object's larger side, at least 20 px) without other objects' pixels; their median colour is the local background. **contrast** = fraction of the object's pixels differing from it by more than 8 grey levels (max over R, G, B). Objects below *Min contrast* (default 6 %) are dropped; the value is saved per object (`contrast` in JSON/CSV). Computed on every 4th pixel in x and y (exact values, no interpolation), ~0.03 s per image.

Measured on two recordings (30 Nov: 10 images; 23 Nov: 2 images with flat black plastic pieces; 92 detections):

| | pixels > 8 levels off | pixels > 20 levels off |
|---|---|---|
| belt patch (5 detections) | 0.3–1.6 % | 0.0 % |
| flat black plastic pieces, 23 Nov (4) | 24.6–69 % | 0.0–2.4 % |
| all other real objects (83) | 26–99 % | 5.9–99 % |

A first version counted pixels > 20 levels off with a 1 % minimum: it removed the belt patch but also flat black pieces, which are only a few grey levels darker than the belt (0.0–0.1 %). At 8 levels both groups are far apart; 6 % lies about 4× from each side. Edge strength along the outline also separates them (patch 1.4–2.0 × the belt texture, objects ≥ 2.5 ×) but with a smaller margin, so it is not used.

With the check: 30 Nov 0 objects on the empty images, 14 / 31 / 23 / 11 on images 6–9 (unchanged); 23 Nov 4 + 4 (unchanged). Limit: an object with almost exactly the belt's colour and no texture would still be dropped; set *Min contrast* to 0 to see everything YOLOE finds.

## 3b. Preview and high quality

Finding the objects on a 1.5 m belt image takes ~0.3 s; drawing the highlights on the full 11-megapixel image and saving it as PNG took ~10 s. So the image is drawn at **preview size** (long side 1600 px, about 0.9 mm per pixel for a belt image) and saved as JPEG; the masks are shrunk for display only, each inside its bounding box. The filter, the object count and the JSON are always computed on the full-resolution masks, so preview and high quality give the same objects (checked: 83 objects on the 7 test images in both modes).

**Show high quality** (app) / `--hq` (folder, CLI) draws on the full-size image from the stored full-resolution masks and saves a PNG with zlib level 1 (lossless; ~1.3 s instead of ~10 s at the default level 6, file ~15 % larger).

## 4. Measured results (Jetson AGX Orin 64 GB, JetPack 7.2, MODE_30W)

**Against Owl-SAM** (VisionFeed model comparison, Dec 2026): the crowded part of the 30 Nov recording (images 6–9), cut like the VisionFeed pipeline into 14 tiles at analysis scale 0.25 (whole belt width per tile); reference = the original Owl-Segment-only on the same tiles, 130 objects; both outputs through the same filter; objects matched when their masks overlap ≥ 0.3.

| | Owl-SAM's objects found | extra | outline IoU | median size diff | s/tile |
|---|---|---|---|---|---|
| YOLOE-26m-pf, fp16 | 127 of 130 | 0 | 0.91 | 4.2 mm | 0.14 |
| YOLOE-26l-pf | 126 | 3 | 0.91 | 3.3 mm | 0.15 |
| YOLOE-26x-pf | 127 | 1 | 0.92 | 3.8 mm | 0.31 |
| YOLOE-11l-pf | 125 | 1 | 0.92 | 2.5 mm | 0.19 |

The 3 objects YOLOE-26m did not report are all Owl-SAM double counts: a printed packet inside a film bag, the inside of a crumpled package, a pouch and its label, each reported by Owl-SAM as item + part.

**In this app**, whole 1.5 m images (same 7 images): 14, 12, 17, 8, 12, 17, 3 objects. Pipeline per image 0.6–1.4 s (YOLOE 0.3–0.45 s incl. full-resolution masks, filter ~0.5 s, preview drawing ~0.2 s); in the browser ~3 s from click to result, *Show high quality* ~3.4 s. Folder mode: 19 s for the 7 images with previews (first image includes loading the model). Image 15 (the densest, from img_0007): all 17 complete items found as one object each; items cut by the image's top/bottom edge or lying beside the belt are not counted.

## 5. Limits

- **Outlines** are coarser than SAM's (prototype masks): median ~4 mm difference, up to ~30 mm on single objects, sometimes straight edges where the mask is cut at its box. Counting is not affected; mm sizes are less exact than with SAM.
- **Type guesses** from the 4,585-word vocabulary are mostly wrong on belt waste ("urinal", "blowfish", "beeper"). With 12 own class names (bottle, bag, film, can, …) as text prompts YOLOE misses 18 % of the objects (whole bottles) and still names many wrongly. Reliable identification needs fine-tuning on labelled belt images.
- **Small tiles:** on 1024 px tiles at full belt resolution (282 mm of belt each) YOLOE splits objects cut by the tile edges into fragments; it needs the whole-belt view (input ≈ 1.1 mm/px).
- Tested on one recording (7 crowded 1.5 m images) only; the reference itself is a model, not hand-made ground truth.
- License: AGPL-3.0 (see README).
