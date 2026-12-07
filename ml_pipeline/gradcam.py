"""Compute Grad-CAM from DenseNet121's final dense block."""
import base64
import io

import numpy as np
import torch
from PIL import Image


def explain(model, tensor):
    captured = []
    handle = model.features.denseblock4.register_forward_hook(
        lambda _layer, _inputs, output: captured.append(output))
    try:
        with torch.enable_grad():
            logits = model(tensor.requires_grad_(True))
            index = int(logits.argmax(dim=1).item())
            features = captured[0]
            gradients, = torch.autograd.grad(logits[0, index], features)
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            heat = (features * weights).sum(dim=1).relu()[0]
            heat = heat / heat.max().clamp_min(1e-12)
            return index, float(logits.softmax(dim=1)[0, index].detach()), heat.detach().cpu().numpy()
    finally:
        handle.remove()


def overlay(image, heatmap, box):
    from .images import SIZE

    heat = Image.fromarray(heatmap.astype(np.float32)).resize(
        (SIZE, SIZE), Image.Resampling.BILINEAR)
    heat = heat.crop(box).resize(image.size, Image.Resampling.BILINEAR)
    alpha = np.asarray(heat)[..., None] * .65
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    blended = pixels * (1-alpha) + np.array([255, 89, 32]) * alpha
    buffer = io.BytesIO()
    Image.fromarray(np.uint8(blended.clip(0, 255))).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
