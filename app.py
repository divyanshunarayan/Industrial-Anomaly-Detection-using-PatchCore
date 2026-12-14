"""
Gradio demo for the PatchCore model.
Put this file, patchcore.py, requirements.txt and your trained checkpoint(s)
(e.g. bottle.pt) in the same folder / Hugging Face Space.
"""
import glob
import os

import gradio as gr
import numpy as np
import torch
from PIL import Image

from patchcore import CROP, PatchCore, denormalize, make_image_transform, overlay

CKPTS = {os.path.splitext(os.path.basename(p))[0]: p for p in sorted(glob.glob("*.pt"))}
if not CKPTS:
    raise SystemExit("No .pt checkpoints found. Run patchcore.py first and copy the file here.")

pc = PatchCore()           # one shared backbone
tf = make_image_transform()
_meta = {}                 # category -> (memory, threshold, vmin, vmax)


def _load(category):
    if category not in _meta:
        meta = pc.load(CKPTS[category])
        _meta[category] = (pc.memory, meta["threshold"], meta["vmin"], meta["vmax"])
    pc.memory = _meta[category][0]
    return _meta[category][1:]


def detect(image, category):
    if image is None:
        return None, "Upload an image first."
    threshold, vmin, vmax = _load(category)
    x = tf(Image.fromarray(image).convert("RGB")).unsqueeze(0)
    amap, score = pc.predict(x)
    score = float(score[0])
    vis = overlay(denormalize(x[0]), amap[0].numpy(), vmin, vmax)
    verdict = "ANOMALOUS" if score > threshold else "NORMAL"
    return vis, f"{verdict}  (score {score:.2f}, threshold {threshold:.2f})"


demo = gr.Interface(
    fn=detect,
    inputs=[gr.Image(type="numpy", label="Upload a product image"),
            gr.Dropdown(list(CKPTS), value=list(CKPTS)[0], label="Category")],
    outputs=[gr.Image(label="Anomaly heatmap"), gr.Text(label="Result")],
    title="PatchCore industrial anomaly detection",
    description="Trained only on defect-free images (MVTec AD). Red areas are the most unusual regions.",
)

if __name__ == "__main__":
    demo.launch()
