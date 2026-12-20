"""Fast tests on a tiny synthetic dataset (no downloads, CPU only)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from imgcls import train
from imgcls.data import build_transforms
from imgcls.gradcam import explain
from imgcls.model import ARCHS, build_model, gradcam_layer, load_checkpoint, predict, set_backbone_trainable
from imgcls.prepare_data import split_folder

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"red": (220, 40, 40), "green": (40, 200, 60), "blue": (40, 60, 220)}


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """3 classes of noisy solid-colour images, split with the real split_folder()."""
    base = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    for name, rgb in COLORS.items():
        (base / "raw" / name).mkdir(parents=True)
        for i in range(20):
            arr = np.clip(np.array(rgb) + rng.normal(0, 25, (48, 48, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(base / "raw" / name / f"{i}.png")
    counts = split_folder(base / "raw", base / "split", val=0.2, test=0.2)
    return base / "split", counts


def test_split_is_stratified_and_complete(dataset):
    split_dir, counts = dataset
    for c in COLORS:
        assert counts[c] == {"test": 4, "val": 4, "train": 12}
        assert len(list((split_dir / "train" / c).iterdir())) == 12


@pytest.mark.parametrize("arch", list(ARCHS))
def test_build_model_heads(arch):
    model = build_model(arch, num_classes=7, pretrained=False)
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 7)
    set_backbone_trainable(model, arch, False)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(ARCHS[arch][2].split(".")[0] in n for n in trainable)


def test_transforms_shape():
    img = Image.new("RGB", (100, 80))
    assert build_transforms(64, train=True)(img).shape == (3, 64, 64)
    assert build_transforms(64, train=False)(img).shape == (3, 64, 64)


def test_train_end_to_end_and_reload(dataset, tmp_path):
    split_dir, _ = dataset
    metrics = train.main([
        "--data-dir", str(split_dir), "--arch", "resnet18", "--no-pretrained", "--img-size", "64",
        "--batch-size", "8", "--head-epochs", "1", "--finetune-epochs", "2", "--lr", "3e-3",
        "--workers", "0", "--device", "cpu", "--out-dir", str(tmp_path),
    ])
    assert (tmp_path / "models" / "model.pt").exists()
    assert (tmp_path / "reports" / "confusion_matrix.png").exists()
    assert len(metrics["history"]) == 3
    assert 0 <= metrics["test_acc"] <= 1 and set(metrics["per_class"]) == set(COLORS)

    model, meta = load_checkpoint(tmp_path / "models" / "model.pt")
    assert meta["classes"] == sorted(COLORS) and "test_acc" in meta
    preds = predict(model, meta, Image.new("RGB", (48, 48), COLORS["red"]), top_k=3)
    assert len(preds) == 3
    assert abs(sum(p for _, p in preds) - 1) < 1e-4
    assert preds == sorted(preds, key=lambda t: -t[1])

    cam = explain(model, gradcam_layer(model, meta["arch"]), meta, Image.new("RGB", (48, 48), COLORS["blue"]))
    assert cam.size == (64, 64)
    # Grad-CAM must not leave hooks behind on the model
    layer = gradcam_layer(model, meta["arch"])
    assert len(layer._forward_hooks) == 0


@pytest.mark.skipif(not (ROOT / "models" / "model.pt").exists(), reason="needs a trained model")
def test_streamlit_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert any("confidence" in m.value for m in at.metric)
