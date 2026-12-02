# YOLOE-26 Object Finder: find and count objects without labels

You give it an image full of objects. It returns:

- the image with **every object highlighted in light blue** and numbered, and
- a **scrollable list** beside the image with the total object count and every object (size and score), each with a tick box to show or hide its highlight.

There is no prompt and no naming. **YOLOE-26m** (prompt-free) finds and outlines every object in **one pass**. This is the same app as [Owl-Segment-only](https://github.com/SeifAH/Owl-Segment-only) (same viewer, same object filters, same outputs), with one model instead of OWLv2 → SAM. It is meant for testing YOLOE against Owl-SAM before replacing it in the VisionFeed pipeline.

| Test: crowded belt (30 Nov recording, images 6–9), 14 analysis tiles, 130 objects found by Owl-SAM | Owl-SAM (OWLv2 + SAM, fp32) | **this app's model** |
|---|---|---|
| Owl-SAM's objects also found (overlap ≥ 0.3) | (reference) | **127**; the 3 others are Owl-SAM double counts (label or inner part counted as a second object) |
| Extra objects | – | **0** |
| Outline: median size difference | – | 4 mm (coarser than SAM) |
| Time per tile, Jetson AGX Orin (30 W) | 3.2 s | **0.14 s** |
| Whole 1.5 m belt image in this app (click to result, preview) | – | **~3 s** (model 0.3 s, filter 0.6 s, drawing 0.2 s; the rest is loading the PNG and the browser) |

```mermaid
flowchart LR
    IMG[Image] --> Y["YOLOE-26m-seg-pf (GPU, fp16)<br/>boxes + masks + type guess<br/>one pass, no prompt"]
    Y --> F["object filters (Owl-Segment-only's)<br/>size, background, duplicates, parts"]
    F --> C["contrast check<br/>drop flat belt patches"]
    C --> OUT["numbered objects<br/>+ list + JSON"]
```

> How it works in detail: **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)**

---

## Quick start (Jetson / Linux)

```bash
./run_app.sh
```

The first start creates the Python environment in `~/.venvs/yoloe-segment` (outside the project folder, like the original) and downloads YOLOE-26m (~82 MB) into `models/`. On the Jetson it reuses the CUDA PyTorch of `~/visionfeed/venv` instead of installing another 5.6 GB copy (set `YOLOESEG_TORCH_FROM=""` to install PyTorch instead). Later starts take a few seconds and work offline.

Open **http://127.0.0.1:7863** (the browser opens automatically if one is available; `NO_BROWSER=1` disables that). Port 7863 lets it run next to the other apps (Owl-SAM on 7862). To reach it from another PC: `YOLOESEG_HOST=0.0.0.0 ./run_app.sh`. Keep the terminal open; Ctrl+C stops the app.

## Quick start (Windows)

Double-click `Run App.bat` (installs `uv`, Python and the packages with CPU PyTorch, like the original). Not tested yet: this app was built and tested on the Jetson.

## Using the app

1. Drop an image into **Input image** and press **Find objects**.
2. Results:
   - **Middle:** every ticked object is highlighted in light blue with its number. With more than 30 objects only the numbers are shown.
   - **Right:** *Total objects detected*, a **Mask all** box, and the scrollable list: each object with its size (% of the image) and score. Untick an object to remove its highlight, tick it to bring it back.
   - **Below:** the time per stage, the **Show high quality** button and the result files.
3. The image is shown and saved as a **preview** (long side 1600 px, JPEG) when it is larger than that: drawing and saving an 11-megapixel belt image at full size takes far longer than finding the objects. Counting is not affected: the filter always works on the full-resolution masks, and the JSON (boxes, areas) is in full-size pixels. Press **Show high quality** to compute the full-size image (about 2–3 s for a 1.5 m belt image); it is then shown and saved as PNG, and your ticks are kept.

Each run saves `outputs/<image>_<timestamp>_annotated_preview.jpg` (or `_annotated.png` for small images / after *Show high quality*) and a matching `.json`.

### Settings

| Setting | What it does | When to change it |
|---|---|---|
| Confidence threshold | How sure YOLOE must be that a region is an object (default 0.1). | Lower it if objects are missed; raise it if there is junk. |
| Min object size | Smallest object kept, as % of the image (default 0.2 %). | Lower it for tiny items. On a 1.5 m belt image 0.2 % is about 40 × 40 mm. |
| Max object size | Larger regions are treated as background. | Raise it when single objects are big in the frame. |
| Min contrast to surroundings | Drops "objects" that do not stand out from what lies around them (default 6 %: at least 6 % of the object's pixels must differ by > 8 grey levels from the surrounding belt). Removes flat patches of the belt, e.g. a slightly darker worn rectangle that YOLOE took for an object on every belt revolution (measured 0.3–1.6 %). Real objects measured ≥ 24.6 %, including flat black plastic pieces without print. | 0 turns it off. |
| Model input size | Long side of the image the model sees (0 = auto: image long side, max 1376 px). | 1376 px = a 1.5 m belt image at ~1.1 mm/px, the tested resolution. Larger finds smaller items but is slower. |
| Object labels | Text on each highlighted object: `#id score`, number only, or none. | Crowded images. |
| Show YOLOE type guess | Shows YOLOE's name for each object in the list (from its built-in 4,585-word vocabulary). | Curiosity only: on belt waste the names are mostly wrong (see HOW_IT_WORKS). |

The score of an object is YOLOE's confidence.

## Processing a whole folder

```bash
./run_on_folder.sh <folder> [--conf 0.1] [--size 0] [--hq] [--min-contrast 6]
```

Every image (`.jpg .jpeg .png .bmp .tif .tiff .webp`) is processed. 7 crowded 1.5 m belt images: ~19 s with previews, ~29 s with `--hq` (full-size PNGs). Results go to `outputs/batch_<timestamp>/`:

| File | Contents |
|---|---|
| `annotated/<image>_preview.jpg` | annotated preview for each input (long side 1600 px); with `--hq`: `<image>.png` at full size |
| `summary.csv` | one row per image: `objects`, `time_s` |
| `objects.csv` | one row per object: `image, id, score, x0, y0, x1, y1, mask_area_px, mask_area_pct, contrast, type_guess` |

Windows: drag a folder onto `Run on Folder.bat`.

## Command line

```bash
PY=~/.venvs/yoloe-segment/bin/python
$PY -m yoloeseg.pipeline samples/crushed_cans.jpg        # one image -> outputs/
$PY -m yoloeseg.pipeline belt.png --conf 0.15 --size 1376 --hq   # --hq: full-size annotated PNG
$PY app.py                                               # the web app
$PY scripts/check_fast.py img1.png img2.jpg              # fast filter/drawing == original (needs ~/seifah/owl-segment-only)
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Port 7863 in use | Close the other app or start with `YOLOESEG_PORT=7864 ./run_app.sh`. |
| `[yoloeseg] backend: ... CPU` although there is a GPU | PyTorch without CUDA: check `~/.venvs/yoloe-segment/bin/python -c "import torch; print(torch.cuda.is_available())"`; on the Jetson the CUDA build comes from `~/visionfeed/venv`. |
| Model missing (offline) | Delete `~/.venvs/yoloe-segment/.models_ok` and run `./run_app.sh` with internet access. |
| Environment broken | Delete `~/.venvs/yoloe-segment` and run `./run_app.sh` again. |

## Project layout

```
run_app.sh / Run App.bat              launcher (setup + start the web app)
run_on_folder.sh / Run on Folder.bat  batch-process all images of a folder -> CSV + annotated images
app.py                                Gradio web UI (same as Owl-Segment-only)
src/yoloeseg/
  engine.py         YOLOE-26m prompt-free: boxes + masks + type guess in one pass (CUDA fp16 / CPU)
  filters.py        Owl-Segment-only's object filter, unchanged (reference)
  filters_fast.py   the same filter computed per bounding box (identical output, ~15x faster on belt images)
  contrast.py       drops detections that do not stand out from their surroundings (flat belt patches)
  pipeline.py       end-to-end pipeline, progress bar, preview / high quality, CLI
  visualize.py      light-blue highlight of the selected objects (drawing per bounding box, identical output)
  models.py         model id, weights folder
scripts/
  setup.sh / setup.bat      shared setup used by the launchers (environment, packages, model)
  download_models.py        pre-download YOLOE-26m
  batch.py                  folder batch processing
  check_fast.py             proves filters_fast/visualize give the original's exact output
samples/                    test images (see samples/SOURCES.md)
docs/HOW_IT_WORKS.md        design, test results, limits
```

## License and credits

- **YOLOE / YOLOE-26:** THU-MIG and Ultralytics, https://docs.ultralytics.com/models/yoloe, used via the `ultralytics` package. **AGPL-3.0** (or a commercial Ultralytics license): using it in a product requires either publishing the product's source under AGPL or buying the license.
- Viewer, filters and app structure: [Owl-Segment-only](https://github.com/SeifAH/Owl-Segment-only).
