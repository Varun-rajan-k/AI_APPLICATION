import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import brainscan_core as bc

st.set_page_config(
    page_title="BrainScan AI Pro",
    page_icon="🧠",
    layout="wide",
)

HF_REPO_ID = "Varun1129/Brain-MRI-Tumor-Detection"
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "model_config.json"

st.title("🧠 BrainScan AI Pro")
st.caption("Brain MRI image classification using a two-model PyTorch ensemble.")

@st.cache_resource
def load_brainscan_models():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    device = torch.device("cpu")
    loaded_models = []
    ensemble_weights = []

    for model_info in config["models"]:
        checkpoint_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=model_info["checkpoint"],
        )

        model = bc.BrainScanSpatialNet(
            backbone_name=model_info["backbone"],
            num_classes=len(config["classes"]),
            pretrained=False,
        )
        state_dict = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        loaded_models.append(model)
        ensemble_weights.append(float(model_info["weight"]))

    return config, loaded_models, ensemble_weights, device


try:
    config, models_list, model_weights, device = load_brainscan_models()
except Exception as exc:
    st.error("The BrainScan AI Pro model could not be loaded.")
    st.exception(exc)
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a brain MRI image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        rgb_image = np.array(image, dtype=np.uint8)

        left, right = st.columns([1, 1])
        with left:
            st.subheader("Uploaded MRI")
            st.image(image, use_container_width=True)

        with st.spinner("Analyzing MRI image..."):
            result = bc.predict_spatial_tta(
                models_list=models_list,
                rgb_uint8=rgb_image,
                image_size=int(config["image_size"]),
                weights=model_weights,
            )

        predicted_class = result["predicted_class"]
        confidence = result["confidence"]

        with right:
            st.subheader("Prediction")
            st.success(f"Predicted class: {predicted_class}")
            st.metric("Model confidence", f"{confidence * 100:.2f}%")

            st.subheader("Class probabilities")
            probability_data = {
                label: float(score) * 100
                for label, score in result["probabilities"].items()
            }
            st.bar_chart(probability_data, horizontal=True)

        st.divider()
        st.subheader("Grad-CAM visualization")
        st.caption(
            "Grad-CAM is an approximate visualization of image regions "
            "that influenced the first ensemble model's prediction."
        )

        try:
            preprocessed = result["preprocessed_rgb"]
            input_tensor = bc.to_imagenet_tensor(preprocessed).unsqueeze(0).to(device)

            heatmap, _, _ = bc.compute_gradcam(
                models_list[0],
                input_tensor,
                target_class=config["classes"].index(predicted_class),
            )

            heatmap_uint8 = np.uint8(np.clip(heatmap, 0, 1) * 255)
            heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(preprocessed, 0.60, heatmap_color, 0.40, 0)

            st.image(
                overlay,
                caption="Grad-CAM overlay (model explanation aid, not a tumor boundary)",
                use_container_width=True,
            )
        except Exception as cam_error:
            st.warning(f"Grad-CAM could not be generated: {cam_error}")

    except Exception as exc:
        st.error(f"Could not process this image: {exc}")

st.divider()
st.warning(
    "**Medical disclaimer:** This AI application is an educational research "
    "prototype, not a medical device. Its predictions are not a diagnosis and "
    "must not be used to rule out a tumor or make treatment decisions. "
    "Always consult a qualified radiologist or medical professional."
)
