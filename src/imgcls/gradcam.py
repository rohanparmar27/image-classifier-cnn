"""Grad-CAM: highlights which parts of the image drove a prediction.

Selvaraju et al., 2017 (https://arxiv.org/abs/1610.02391).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image
from torch import nn

from imgcls.data import build_transforms


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

    def _save(self, module, inputs, output):
        self.activations = output
        output.register_hook(lambda grad: setattr(self, "gradients", grad))

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        # Hook only for this call, so repeated explanations don't pile up hooks on the model.
        handle = self.target_layer.register_forward_hook(self._save)
        try:
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = self.model(x.requires_grad_(True))
                if class_idx is None:
                    class_idx = int(logits.argmax(1))
                logits[0, class_idx].backward()
        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)          # importance of each channel
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def explain(model, target_layer, meta: dict, image: Image.Image, class_idx=None, device="cpu", alpha=0.45):
    """Return a PIL image with the Grad-CAM heatmap blended over the (resized) input."""
    size = meta["img_size"]
    x = build_transforms(size, train=False)(image.convert("RGB")).unsqueeze(0).to(device)
    cam = GradCAM(model, target_layer)(x, class_idx)
    base = build_transforms_display(image, size)
    heat = (colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    blended = (1 - alpha) * np.asarray(base, dtype=np.float32) + alpha * heat
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))


def build_transforms_display(image: Image.Image, size: int) -> Image.Image:
    """Same geometry as evaluation (resize + center crop), without normalisation."""
    from torchvision import transforms
    return transforms.Compose([transforms.Resize(int(size * 1.14)), transforms.CenterCrop(size)])(
        image.convert("RGB"))
