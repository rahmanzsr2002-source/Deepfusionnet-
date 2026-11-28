"""Grad-CAM for the DeepFusionNet Patch-CNN branch.

The CNN branch cuts the 224x224 view into 112x112 patches (a 2x2 grid), runs one shared
EfficientNetV2-S on every patch and pools the results.  Grad-CAM is taken on the last
convolutional feature map of that encoder, for the class the model predicted.  The four
per-patch maps are stitched back into one map that covers the whole image, upsampled and
drawn over the picture as a heat-map.
"""
import base64
from io import BytesIO

import numpy as np
from PIL import Image

_BICUBIC = getattr(Image, "Resampling", Image).BICUBIC


def _jet(v):
    """v in [0, 1] (any shape) -> float RGB array in [0, 1] (classic 'jet' colour map)."""
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def render_overlay(cam, image, max_alpha=0.65):
    """cam: 2-D float array (any size, >= 0).  image: RGB PIL image.  Returns a PNG data URL."""
    image = image.convert("RGB")
    w, h = image.size
    cam = np.asarray(cam, dtype=np.float32)
    cam = cam - cam.min()
    peak = float(cam.max())
    cam = cam / peak if peak > 1e-12 else np.zeros_like(cam)

    heat = Image.fromarray((cam * 255).astype(np.uint8), mode="L").resize((w, h), _BICUBIC)
    v = np.asarray(heat, dtype=np.float32) / 255.0
    base = np.asarray(image, dtype=np.float32) / 255.0
    alpha = (max_alpha * v)[..., None]
    out = (1.0 - alpha) * base + alpha * _jet(v)
    out_img = Image.fromarray((np.clip(out, 0.0, 1.0) * 255).astype(np.uint8), mode="RGB")

    buf = BytesIO()
    out_img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def compute_cam(model, raw, target_class):
    """raw: (1, 3, S, S) tensor in [0, 1] (the whole image resized to S x S).
    Returns a 2-D numpy Grad-CAM map, or None when the model has no patch-CNN branch."""
    import torch
    import torch.nn.functional as F

    cnn = getattr(model, "cnn", None)
    if cnn is None or not hasattr(cnn, "cnn") or not hasattr(cnn, "grids") or len(cnn.grids) != 1:
        return None
    grid = int(cnn.grids[0])  # patches per side, 2 for the 224 view cut into 112 px patches

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    # Only the gradient with respect to the CNN feature map is needed.  The weights are frozen for
    # a moment and the feature map is turned into a fresh leaf tensor, so no graph is built for the
    # ViT and frequency branches (faster, far less memory).  Everything is restored afterwards.
    saved = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in saved:
        p.requires_grad_(False)

    store = {}

    def keep_feature_map(_module, _inputs, out):
        leaf = out.detach().requires_grad_(True)
        store["feats"] = leaf
        return leaf

    handle = cnn.cnn.features.register_forward_hook(keep_feature_map)
    try:
        with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
            logits = model(raw.detach().to(device).float())
            score = logits[0, int(target_class)]
            feats = store["feats"]  # (grid*grid, C, h, w) - one feature map per patch
            grads = torch.autograd.grad(score, feats)[0]
    finally:
        handle.remove()
        for p, flag in saved:
            p.requires_grad_(flag)
        model.train(was_training)

    feats = feats.detach()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cams = F.relu((weights * feats).sum(dim=1))  # (grid*grid, h, w)
    n, h, w = cams.shape
    if n != grid * grid:
        return None
    # patches are numbered row by row, so put them back in a grid-by-grid mosaic
    mosaic = cams.reshape(grid, grid, h, w).permute(0, 2, 1, 3).reshape(grid * h, grid * w)
    return mosaic.cpu().numpy()


def make_gradcam(model, raw_global, display_image, target_class):
    """Returns (data_url, note).  data_url is None if Grad-CAM could not be produced."""
    cam = compute_cam(model, raw_global, target_class)
    if cam is None:
        return None, "Grad-CAM needs the patch-CNN branch, which this checkpoint does not have."
    return render_overlay(cam, display_image), None
