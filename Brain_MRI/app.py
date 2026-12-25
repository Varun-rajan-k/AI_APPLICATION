"""BrainScan AI Pro - Streamlit page.

Pipeline:
  1. Input validation + brain-MRI gatekeeper (ResNet18) rejects non-brain / look-alike
     uploads (other-body MRI, CT, X-ray, ultrasound, photos, figures).
  2. Four-class brain tumor classifier: spatial-attention PyTorch ensemble
     (EfficientNet-B0 + ResNet34, 6-view TTA) blended with the converted Keras
     EfficientNet-B0 classifier (ONNX) and calibrated class log-biases.
  3. Output clearly states NO TUMOR or TUMOR + category with probabilities.
"""
from pathlib import Path
import json
import os
import sys

import streamlit as st
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))

import brain_mri_gate as gate

st.set_page_config(page_title="BrainScan AI Pro", layout="wide")
st.title("BrainScan AI Pro")
st.caption(
    "Brain MRI input screening followed by a calibrated four-class research classifier "
    "(glioma, meningioma, pituitary tumor, no tumor)."
)

HF_REPO = "Varun1129/Brain-MRI-Tumor-Detection"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_DISPLAY = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary Tumor",
}


@st.cache_resource
def load_gate():
    cfg_path = HERE / "brain_mri_gate_config.json"
    ckpt_path = HERE / "brain_mri_gate.pt"
    if not cfg_path.exists() or not ckpt_path.exists():
        return None, None, None
    cfg = json.loads(cfg_path.read_text())
    model = gate.build_gate(pretrained=False)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model, float(cfg.get("brain_mri_accept_threshold", 0.90)), cfg


@st.cache_resource
def load_tumor_models():
    import brainscan_core as bc

    cfg = json.loads((HERE / "model_config.json").read_text())
    models_list, weights = [], []
    for entry in cfg["models"]:
        path = hf_hub_download(repo_id=HF_REPO, filename=entry["checkpoint"])
        model = bc.BrainScanSpatialNet(entry["backbone"], num_classes=4, pretrained=False)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(DEVICE).eval()
        models_list.append(model)
        weights.append(float(entry["weight"]))
    return bc, models_list, weights, cfg


@st.cache_resource
def load_keras_onnx():
    """Load the converted Keras EfficientNet-B0 classifier (TF-free ONNX runtime)."""
    cfg = json.loads((HERE / "model_config.json").read_text())
    calib = cfg.get("calibration", {})
    onnx_path = HERE / calib.get("keras_onnx_checkpoint", "brainscan_keras_ensemble.onnx")
    if not onnx_path.exists():
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
        opts.inter_op_num_threads = 1
        return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    except Exception:
        return None


st.info("Upload a brain MRI image. The app checks the image type before tumor classification.")

gate_model, gate_threshold, gate_cfg = load_gate()
if gate_model is None:
    st.error(
        "Brain MRI screening is not configured yet. For safety, predictions are disabled. "
        "Add brain_mri_gate.pt and brain_mri_gate_config.json to this folder."
    )
    st.stop()

uploaded = st.file_uploader("Upload brain MRI", type=["jpg", "jpeg", "png", "bmp", "webp"])
if uploaded:
    image, err = gate.validate_image_file(uploaded)
    if err:
        st.error(err)
        st.stop()

    left, right = st.columns(2)
    with left:
        st.subheader("Uploaded image")
        st.image(image, width="stretch")

    with st.spinner("Checking whether this is a brain MRI..."):
        accepted, p_brain, message = gate.check_brain_mri(
            gate_model,
            image,
            threshold=gate_threshold,
            device=DEVICE,
            image_size=int(gate_cfg.get("image_size", 224)) if gate_cfg else 224,
        )

    st.write(f"Brain MRI screening score: **{p_brain * 100:.2f}%**")
    if not accepted:
        st.error(
            "IMAGE REJECTED - This does not look like a brain MRI scan. "
            "Only brain MRI scans are accepted (other-body MRI, CT, X-ray, ultrasound, "
            "photos and figures are rejected). Upload a clear axial/coronal/sagittal brain MRI."
        )
        st.stop()

    st.success("Brain MRI screening passed. Proceeding to tumor classification.")

    with st.spinner("Running calibrated multi-model ensemble analysis..."):
        try:
            bc, models_list, weights, cfg = load_tumor_models()
            onnx_session = load_keras_onnx()
            calib = cfg.get("calibration", {})
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            result = bc.predict_spatial_tta(
                models_list,
                rgb,
                image_size=int(cfg.get("image_size", 224)),
                weights=weights,
                onnx_session=onnx_session,
                keras_weight=float(calib.get("keras_weight", 0.5)) if onnx_session is not None else 0.0,
                class_bias=calib.get("class_log_bias"),
            )
        except Exception as e:  # noqa: BLE001
            st.exception(e)
            st.stop()

    pred_cls = result["predicted_class"]
    probs = result["probabilities"]

    with right:
        st.subheader("Result")
        if pred_cls == "notumor":
            st.success(f"NO TUMOR DETECTED ({result['confidence'] * 100:.1f}% confidence)")
        else:
            st.error(
                f"TUMOR DETECTED - {CLASS_DISPLAY[pred_cls]} "
                f"({result['confidence'] * 100:.1f}% confidence)"
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction", "NO TUMOR" if pred_cls == "notumor" else f"TUMOR: {CLASS_DISPLAY[pred_cls]}")
        m2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
        m3.metric("Tumor probability", f"{result['tumor_probability'] * 100:.2f}%")

        prob_df = pd.DataFrame(
            {
                "Probability (%)": [
                    probs["glioma"] * 100,
                    probs["meningioma"] * 100,
                    probs["pituitary"] * 100,
                    probs["notumor"] * 100,
                ]
            },
            index=["Glioma", "Meningioma", "Pituitary tumor", "No tumor"],
        )
        st.bar_chart(prob_df)
        st.dataframe(
            prob_df.round(2),
            width="stretch",
        )

        with st.expander("Model details"):
            st.write(
                {
                    "Brain MRI gate probability": round(float(p_brain), 4),
                    "Spatial ensemble (PyTorch, 6-view TTA)": {
                        CLASS_DISPLAY[c]: round(float(result["pytorch_probabilities"][c]), 4)
                        for c in bc.CLASSES
                    },
                    "Keras EfficientNet-B0 (ONNX) blended": (
                        "unavailable - PyTorch ensemble only"
                        if onnx_session is None
                        else f"blended at weight {float(calib.get('keras_weight', 0.5)):.2f}"
                    ),
                    "Decision rule": "argmax of calibrated class probabilities after 50/50 blend",
                }
            )

    st.warning(
        "Research prototype only. This output is not a diagnosis. "
        "A negative or high-confidence result cannot rule out disease. "
        "Consult a qualified radiologist."
    )
    st.caption(
        "The input gate rejects non-brain uploads but cannot guarantee rejection of every "
        "unfamiliar or deliberately deceptive image. Performance depends on the diversity and "
        "quality of training data. The gate was trained on brain MRI scans (axial/coronal/sagittal) "
        "vs other-body MRI, CT, X-ray, ultrasound, photos and figures."
    )
