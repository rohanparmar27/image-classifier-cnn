"""Streamlit demo: upload an image, get top-5 predictions and a Grad-CAM explanation.

    streamlit run app.py
"""

import json
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from imgcls.gradcam import explain  # noqa: E402
from imgcls.model import gradcam_layer, load_checkpoint, predict  # noqa: E402

MODEL_PATH = ROOT / "models" / "model.pt"
METRICS_PATH = ROOT / "reports" / "metrics.json"
EXAMPLES = ROOT / "assets" / "examples"

st.set_page_config(page_title="Image Classifier", page_icon="🛰️", layout="wide")


@st.cache_resource
def get_model():
    model, meta = load_checkpoint(MODEL_PATH, "cpu")
    return model, meta


def pretty(name: str) -> str:
    return "".join(" " + c if c.isupper() and i else c for i, c in enumerate(name)).strip()


if not MODEL_PATH.exists():
    st.error("No trained model found. Run `make data train` first (see README).")
    st.stop()

model, meta = get_model()

# ---- sidebar: model card --------------------------------------------------
with st.sidebar:
    st.header("Model")
    st.write(f"**Architecture:** {meta['arch']} (ImageNet-pretrained, fine-tuned)")
    st.write(f"**Dataset:** {meta.get('dataset', '?')} · {len(meta['classes'])} classes")
    if "test_acc" in meta:
        c1, c2 = st.columns(2)
        c1.metric("Test accuracy", f"{meta['test_acc']:.1%}")
        c2.metric("Macro F1", f"{meta['test_macro_f1']:.3f}")
    with st.expander("Classes"):
        st.write(", ".join(pretty(c) for c in meta["classes"]))
    show_cam = st.toggle("Show Grad-CAM explanation", value=True)
    if METRICS_PATH.exists() and (ROOT / "reports" / "confusion_matrix.png").exists():
        with st.expander("Evaluation details"):
            st.image(str(ROOT / "reports" / "confusion_matrix.png"))
            per_class = json.loads(METRICS_PATH.read_text())["per_class"]
            st.dataframe({pretty(k): v for k, v in per_class.items()})

# ---- main ------------------------------------------------------------------
st.title("🛰️ Transfer-learning image classifier")
st.caption("Upload an image or pick an example. The model returns its top-5 guesses; "
           "Grad-CAM shows which pixels drove the top prediction.")

source = st.radio("Image source", ["Example", "Upload"], horizontal=True, label_visibility="collapsed")
image, label = None, None
if source == "Upload":
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"])
    if file:
        image, label = Image.open(file), file.name
else:
    examples = sorted(EXAMPLES.glob("*")) if EXAMPLES.exists() else []
    if examples:
        choice = st.selectbox("Example image (true class)", examples, format_func=lambda p: pretty(p.stem))
        image, label = Image.open(choice), pretty(choice.stem)
    else:
        st.info("No example images yet. Upload one instead.")

if image is not None:
    preds = predict(model, meta, image, top_k=5)
    top_class, top_p = preds[0]
    left, mid, right = st.columns([1, 1, 1.3])
    with left:
        st.subheader("Input")
        st.image(image.convert("RGB"), caption=label, use_container_width=True)
    with mid:
        st.subheader("Grad-CAM")
        if show_cam:
            cam = explain(model, gradcam_layer(model, meta["arch"]), meta, image)
            st.image(cam, caption=f"evidence for '{pretty(top_class)}'", use_container_width=True)
        else:
            st.write("Turned off in the sidebar.")
    with right:
        st.subheader("Prediction")
        st.metric(pretty(top_class), f"{top_p:.1%} confidence")
        if top_p < 0.5:
            st.warning("Low confidence: the image may be outside what the model was trained on.")
        for cls, p in preds:
            st.progress(p, text=f"{pretty(cls)}: {p:.1%}")

