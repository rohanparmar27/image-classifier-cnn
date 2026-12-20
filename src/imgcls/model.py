"""Pretrained backbones with a new classification head, plus checkpoint helpers."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models

from imgcls.data import build_transforms

# arch -> (constructor, weights, attribute path of the final Linear layer, Grad-CAM target layer)
ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT, "fc", "layer4"),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT, "fc", "layer4"),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT, "classifier.1", "features"),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT,
                           "classifier.3", "features"),
}


def _get(module: nn.Module, path: str) -> nn.Module:
    for part in path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def _set(module: nn.Module, path: str, value: nn.Module) -> None:
    *parents, last = path.split(".")
    for part in parents:
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    if last.isdigit():
        module[int(last)] = value
    else:
        setattr(module, last, value)


def build_model(arch: str, num_classes: int, pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    ctor, weights, head_path, _ = ARCHS[arch]
    model = ctor(weights=weights if pretrained else None)
    in_features = _get(model, head_path).in_features
    _set(model, head_path, nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes)))
    return model


def head_module(model: nn.Module, arch: str) -> nn.Module:
    return _get(model, ARCHS[arch][2])


def gradcam_layer(model: nn.Module, arch: str) -> nn.Module:
    layer = _get(model, ARCHS[arch][3])
    return layer[-1] if isinstance(layer, nn.Sequential) else layer


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    for p in model.parameters():
        p.requires_grad = trainable
    for p in head_module(model, arch).parameters():
        p.requires_grad = True


def pick_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    meta = ckpt["meta"]
    model = build_model(meta["arch"], len(meta["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), meta


@torch.no_grad()
def predict(model: nn.Module, meta: dict, image: Image.Image, device="cpu", top_k: int = 5):
    """Return [(class, probability), ...] sorted by probability."""
    x = build_transforms(meta["img_size"], train=False)(image.convert("RGB")).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0].cpu()
    top = torch.topk(probs, k=min(top_k, len(meta["classes"])))
    return [(meta["classes"][i], float(p)) for p, i in zip(top.values, top.indices)]
