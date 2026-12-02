"""Gradio UI: upload an image -> every object highlighted in light blue; tick objects in the list to show/hide.

Same app as Owl-Segment-only, with YOLOE-26m (prompt-free) instead of OWLv2 + SAM.
"""
from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
from PIL import Image

from yoloeseg.pipeline import Settings, YoloePipeline
from yoloeseg.visualize import object_label, viewer_html

PORT = int(os.environ.get("YOLOESEG_PORT", 7863))      # 7860-7862: the other apps (Owl-SAM is 7862)
HOST = os.environ.get("YOLOESEG_HOST", "127.0.0.1")    # 0.0.0.0 to reach it from another PC on the network
PIPE = YoloePipeline()

CSS = """
.gradio-container{max-width:1600px !important}
#obj-list .wrap{display:flex;flex-direction:column;flex-wrap:nowrap;gap:2px;max-height:560px;overflow-y:auto}
#obj-list label{width:100%;font-variant-numeric:tabular-nums}
#obj-total{font-size:20px;font-weight:700}
#ov-wrap{display:flex;justify-content:center;align-items:center;min-height:640px}
#ov-wrap .ov-box{position:relative;display:inline-block;line-height:0}
#ov-wrap .ov-base{display:block;max-width:100%;max-height:640px}
#ov-wrap .ov{position:absolute;pointer-events:none}
"""
EMPTY_VIEW = '<div id="ov-wrap" style="opacity:.6">The highlighted objects appear here.</div>'

# Ticking runs only in the browser: each object's highlight is a ready-made layer that is shown or hidden.
# The scripts read the tick boxes on the page (Gradio hands js handlers the value from before the click).
# List row i and layer i are the same object.
JS_SELECT = """() => {
  const boxes = [...document.querySelectorAll('#obj-list input[type=checkbox]')];
  const layers = document.querySelectorAll('#ov-wrap .ov');
  boxes.forEach((b, i) => { if (layers[i]) layers[i].style.display = b.checked ? '' : 'none'; });
  const all = document.querySelector('#mask-all input');
  if (all) all.checked = boxes.length > 0 && boxes.every(b => b.checked);
}"""
JS_MASK_ALL = """() => {
  const on = document.querySelector('#mask-all input').checked;
  // click the boxes that differ, so Gradio's list value follows; each click re-runs JS_SELECT
  document.querySelectorAll('#obj-list input[type=checkbox]').forEach(b => { if (b.checked !== on) b.click(); });
  document.querySelectorAll('#ov-wrap .ov').forEach(e => { e.style.display = on ? '' : 'none'; });
}"""


def _total(n: int, dropped: int = 0) -> str:
    if n:
        return f"Total objects detected: {n}"
    if dropped:
        return f"No objects found ({dropped} flat belt patch(es) ignored, see below)."
    return "No objects found. Try a lower confidence threshold."


def run(image_path, conf, min_area, max_area, size, min_contrast, label_style, show_type, progress=gr.Progress()):
    if not image_path:
        raise gr.Error("Please upload an image first.")
    progress(0.0, desc="Starting...")
    s = Settings(min_conf=conf, min_area=min_area / 100, max_area=max_area / 100, size=int(size),
                 min_contrast=min_contrast / 100, label_style=label_style)
    res = PIPE.run(Image.open(image_path), s, progress=lambda frac, desc: progress(frac, desc=desc))
    progress(1.0, desc="Saving results...")
    img, js = res.save(Path(image_path).stem)
    mode = (f"preview {res.image.width} x {res.image.height} px (press **Show high quality** for full size)"
            if res.is_preview else f"full size {res.image.width} x {res.image.height} px")
    dropped = res.timings.get("dropped_low_contrast", 0)
    info = ("**Timings (s):** " + " · ".join(f"{k} {v}" for k, v in res.timings.items()
                                            if k not in ("input_px", "dropped_low_contrast"))
            + f" · model input {res.timings.get('input_px')} px"
            + (f"\n\nRemoved {dropped} flat patch(es) that do not stand out from their surroundings "
               f"(Settings > Min contrast)." if dropped else "")
            + f"\n\nShown: {mode}. Saved to `{img}`")
    ids = [o["id"] for o in res.objects]
    choices = [(object_label(o, _area(res), show_type), o["id"]) for o in res.objects]
    state = {"res": res, "hq": not res.is_preview, "json": str(js), "info": info}
    view = viewer_html(res.image, res.view_objects, res.masks, label_style=label_style)
    return (view, _total(len(ids), dropped), gr.update(value=bool(ids), interactive=bool(ids)),
            gr.update(choices=choices, value=ids), info, [str(img), str(js)], state,
            gr.update(interactive=res.is_preview and bool(ids)))


def _area(res) -> int:
    """Full-size image area: object sizes (mask_area) are in full-size pixels."""
    im = res.image_full or res.image
    return im.width * im.height


def high_quality(state, label_style, progress=gr.Progress()):
    """Only on request: draw every object on the full-size image, show it, save the full PNG."""
    if not state:
        raise gr.Error("Run Find objects first.")
    res = state["res"]
    progress(0.1, desc="Drawing the full-size image...")
    _, png, dt = res.high_quality(label_style)
    progress(0.7, desc="Building the full-size view...")
    view = viewer_html(res.image_full, res.objects, res.masks_full, label_style=label_style)
    state = {**state, "hq": True}
    info = state["info"].split("\n\nShown:")[0] + (f" · high quality {dt:.2f}\n\nShown: full size "
                                                    f"{res.image_full.width} x {res.image_full.height} px. "
                                                    f"Saved to `{png}`")
    return view, [str(png), state["json"]], info, state, gr.update(interactive=False)


def relabel(state, label_style):
    """Label style changed: rebuild the layers (the only display change that needs Python); JS_SELECT then
    re-applies the ticks. Keeps the current mode (preview or high quality)."""
    if not state:
        return EMPTY_VIEW
    res = state["res"]
    if state["hq"]:
        return viewer_html(res.image_full, res.objects, res.masks_full, label_style=label_style)
    return viewer_html(res.image, res.view_objects, res.masks, label_style=label_style)


def retype(state, show_type):
    """Type-guess display changed: rewrite the list labels, keep every object ticked."""
    if not state:
        return gr.update()
    res = state["res"]
    return gr.update(choices=[(object_label(o, _area(res), show_type), o["id"]) for o in res.objects],
                     value=[o["id"] for o in res.objects])


with gr.Blocks(title="YOLOE-26 Object Finder", css=CSS) as demo:
    gr.Markdown(
        "# YOLOE-26 Object Finder\n"
        "YOLOE-26m finds and outlines every object in one pass. No prompt, no labels: objects are numbered and "
        "counted. Tick objects in the list to highlight them."
    )
    state = gr.State(None)
    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            inp = gr.Image(type="filepath", label="Input image", height=300)
            btn = gr.Button("Find objects", variant="primary")
            with gr.Accordion("Settings", open=False):
                conf = gr.Slider(0.02, 0.5, 0.1, step=0.01, label="Confidence threshold",
                                 info="How sure YOLOE must be that a region is an object. "
                                      "Lower finds more, but also more junk")
                min_area = gr.Slider(0.05, 5, 0.2, step=0.05, label="Min object size (% of image)")
                max_area = gr.Slider(1, 80, 25, step=1, label="Max object size (% of image)",
                                     info="Bigger regions are treated as background")
                min_contrast = gr.Slider(0, 30, 6, step=1, label="Min contrast to surroundings (%)",
                                         info="Drops 'objects' that do not stand out from what lies around them "
                                              "(e.g. darker patches of the belt). % of an object's pixels that "
                                              "must differ by > 8 grey levels. 0 = off")
                size = gr.Slider(0, 2048, 0, step=32, label="Model input size (long side, px)",
                                 info="0 = auto: image long side, max 1376 (a 1.5 m belt image at ~1.1 mm/px). "
                                      "Larger finds smaller items, slower")
                label_style = gr.Radio(["auto", "full", "number", "none"], value="auto", label="Object labels",
                                       info="auto = '#id score' up to 30 objects, then numbers only")
                show_type = gr.Checkbox(False, label="Show YOLOE type guess in the list",
                                        info="Name from YOLOE's built-in vocabulary; often wrong on belt waste")
        with gr.Column(scale=3):
            view = gr.HTML(EMPTY_VIEW, label="Objects")
        with gr.Column(scale=1, min_width=260):
            total = gr.Markdown("Upload an image and press **Find objects**.", elem_id="obj-total")
            mask_all = gr.Checkbox(False, label="Mask all", interactive=False, elem_id="mask-all")
            # interactive=True: no Python event reads these boxes, so Gradio would otherwise disable them
            obj_list = gr.CheckboxGroup([], label="Objects (size · score)", elem_id="obj-list", interactive=True)
    with gr.Row():
        hq_btn = gr.Button("Show high quality", interactive=False, size="sm",
                           elem_id="hq-btn")      # full-size image + PNG, computed only on request
    info = gr.Markdown()
    out_files = gr.File(label="Results: annotated image (all objects; preview JPEG or full-size PNG) and JSON",
                        file_count="multiple")

    btn.click(run, [inp, conf, min_area, max_area, size, min_contrast, label_style, show_type],
              [view, total, mask_all, obj_list, info, out_files, state, hq_btn])
    hq_btn.click(high_quality, [state, label_style], [view, out_files, info, state, hq_btn]).then(
        None, None, None, js=JS_SELECT)
    # fn=None + js: these run only in the browser. .input fires on user clicks only, so the boxes don't loop.
    mask_all.input(None, None, None, js=JS_MASK_ALL)
    obj_list.input(None, None, None, js=JS_SELECT)
    label_style.input(relabel, [state, label_style], view).then(None, None, None, js=JS_SELECT)
    show_type.input(retype, [state, show_type], obj_list).then(None, None, None, js=JS_SELECT)


if __name__ == "__main__":
    demo.queue().launch(server_name=HOST, server_port=PORT, inbrowser=not os.environ.get("NO_BROWSER"))
