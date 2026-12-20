
from pathlib import Path
import json
import streamlit as st
import numpy as np
import torch
from PIL import Image
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
import sys
sys.path.insert(0, str(HERE))
import brain_mri_gate as gate

st.set_page_config(page_title="BrainScan AI Pro", page_icon="🧠", layout="wide")
st.title("🧠 BrainScan AI Pro")
st.caption("Brain MRI input screening followed by a four-class research classifier.")

HF_REPO = "Varun1129/Brain-MRI-Tumor-Detection"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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
        models_list.append(model); weights.append(float(entry["weight"]))
    return bc, models_list, weights, cfg

st.info("Upload a brain MRI image. The app checks the image type before tumor classification.")
gate_model, gate_threshold, gate_cfg = load_gate()
if gate_model is None:
    st.error(
        "Brain MRI screening is not configured yet. For safety, predictions are disabled. "
        "Train the input-validation model, then add brain_mri_gate.pt and "
        "brain_mri_gate_config.json to this folder."
    )
    st.stop()

uploaded = st.file_uploader("Upload brain MRI", type=["jpg","jpeg","png","bmp","webp"])
if uploaded:
    image, err = gate.validate_image_file(uploaded)
    if err:
        st.error(err); st.stop()
    left, right = st.columns(2)
    with left:
        st.subheader("Uploaded image")
        st.image(image, use_container_width=True)
    with st.spinner("Checking whether this is a brain MRI..."):
        accepted, p_brain, message = gate.check_brain_mri(
            gate_model, image, threshold=gate_threshold, device=DEVICE
        )
    st.write(f"Brain MRI screening score: **{p_brain*100:.2f}%**")
    if not accepted:
        st.error("🚫 Image rejected. " + message)
        st.stop()
    st.success("✅ Brain MRI screening passed. Proceeding to tumor classification.")
    with st.spinner("Running spatial ensemble analysis..."):
        try:
            bc, models_list, weights, cfg = load_tumor_models()
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            result = bc.predict_spatial_tta(
                models_list, rgb,
                image_size=int(cfg.get("image_size",224)), weights=weights
            )
        except Exception as e:
            st.exception(e)
            st.stop()
    with right:
        st.subheader("Research model output")
        st.metric("Predicted class", result["predicted_class"])
        st.metric("Classifier confidence", f'{result["confidence"]*100:.2f}%')
        st.bar_chart(result["probabilities"])
    st.warning(
        "Research prototype only. This output is not a diagnosis. "
        "A negative or high-confidence result cannot rule out disease. "
        "Consult a qualified radiologist."
    )
    st.caption(
        "The input gate reduces out-of-domain uploads but cannot guarantee rejection "
        "of every unfamiliar or deliberately deceptive image. Performance depends on "
        "the diversity and quality of its training data."
    )
