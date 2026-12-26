"""BrainScan AI Pro - Streamlit page.

Pipeline:
  1. Input validation + brain-MRI gatekeeper (ResNet18) rejects non-brain / look-alike
     uploads (other-body MRI, CT, X-ray, ultrasound, photos, figures).
  2. Four-class brain tumor classifier: spatial-attention PyTorch ensemble
     (EfficientNet-B0 + ResNet34, 6-view TTA) blended with the converted Keras
     EfficientNet-B0 classifier (ONNX) and calibrated class log-biases.
  3. TumorSafe second-opinion safety net: when stage 2 says NO TUMOR, the same
     trained models are re-run with distortion-safe preprocessing, EffNet-dominant
     weights, combined-tumor quadrant rescue and ring-lesion cues (bright-rim or
     dark-rim/bright-core with focal-crop support); the NO TUMOR result is overridden
     only when second-opinion tumor evidence is strong.
  4. Output clearly states NO TUMOR or TUMOR + category with probabilities.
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

BRAINSCAN_CORE_VERSION = "v5"
MODEL_CACHE_KEY = "v5-tumorsafe-2026-12-25"


def load_brainscan_core():
    """Import brainscan_core, refreshing it if the cloud runtime kept an older
    module from before a redeploy (Streamlit hot-reloads app.py but may keep
    already-imported modules in sys.modules)."""
    import importlib

    bc_mod = importlib.import_module("brainscan_core")
    if getattr(bc_mod, "TUMORSAFE_VERSION", None) != BRAINSCAN_CORE_VERSION:
        bc_mod = importlib.reload(bc_mod)
    return bc_mod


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
def load_tumor_models(cache_key: str = MODEL_CACHE_KEY):
    cfg = json.loads((HERE / "model_config.json").read_text())
    models_list, weights = [], []
    for entry in cfg["models"]:
        path = hf_hub_download(repo_id=HF_REPO, filename=entry["checkpoint"])
        model = load_brainscan_core().BrainScanSpatialNet(entry["backbone"], num_classes=4, pretrained=False)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(DEVICE).eval()
        models_list.append(model)
        weights.append(float(entry["weight"]))
    return models_list, weights, cfg


@st.cache_resource
def load_retrained_tumor_models(cache_key: str = MODEL_CACHE_KEY):
    """Load the retrained TumorSafe v2 checkpoints shipped in Brain_MRI/."""
    cfg = json.loads((HERE / "model_config.json").read_text())
    rcfg = dict(cfg.get("retrained_tumor_safe", {}))
    models_list, weights = [], []
    if not rcfg.get("enabled", False):
        return models_list, weights, rcfg
    bc = load_brainscan_core()
    for entry in rcfg.get("models", []):
        ckpt = HERE / entry["checkpoint"]
        if not ckpt.exists():
            return [], [], rcfg
        model = bc.BrainScanSpatialNet(entry["backbone"], num_classes=4, pretrained=False)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(DEVICE).eval()
        models_list.append(model)
        weights.append(float(entry["weight"]))
    return models_list, weights, rcfg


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
            bc = load_brainscan_core()
            models_list, weights, cfg = load_tumor_models(MODEL_CACHE_KEY)
            retrained_models, retrained_weights, retrained_cfg = load_retrained_tumor_models(MODEL_CACHE_KEY)
            onnx_session = load_keras_onnx()
            calib = cfg.get("calibration", {})
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            image_size = int(cfg.get("image_size", 224))
            result = bc.predict_spatial_tta(
                models_list,
                rgb,
                image_size=image_size,
                weights=weights,
                onnx_session=onnx_session,
                keras_weight=float(calib.get("keras_weight", 0.5)) if onnx_session is not None else 0.0,
                class_bias=calib.get("class_log_bias"),
            )
            if retrained_weights:
                retrained_cfg = dict(retrained_cfg)
                retrained_cfg["model_weights"] = retrained_weights
            result, safety_info = bc.apply_tumor_safe_safety_net(
                result,
                models_list,
                rgb,
                cfg.get("tumor_safe_safety_net", {}),
                image_size=image_size,
                retrained_models=retrained_models,
                retrained_cfg=retrained_cfg,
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
            if safety_info.get("triggered"):
                primary = result.get("primary_result", {})
                primary_tp = float(primary.get("tumor_probability", 1.0)) * 100.0
                source = safety_info.get("trigger_source")
                if source == "dark_rim_focal":
                    evidence = (
                        "a dark-rim (ring-like heterogeneous) lesion cue plus focal-crop model evidence "
                        "triggered an override "
                        f"(focal tumor probability {float(safety_info.get('focal_crop_tumor_prob') or 0.0) * 100:.1f}%)"
                    )
                elif source == "bright_ring_v2":
                    evidence = (
                        "the second-opinion TumorSafe v2 branch found strong tumor evidence plus a bright "
                        "closed-ring lesion cue "
                        f"(v2 tumor probability {float(safety_info['v2_effective_tumor_prob']) * 100:.1f}%)"
                    )
                elif source == "retrained_v2":
                    evidence = (
                        "the retrained TumorSafe v2 rescue branch found strong tumor evidence "
                        f"(retrained v2 tumor probability {float(safety_info.get('retrained_effective_tumor_prob') or 0.0) * 100:.1f}%)"
                    )
                else:
                    ring_note = (
                        " plus a bright closed-ring lesion cue"
                        if safety_info.get("ring_cue_detected") else ""
                    )
                    evidence = (
                        "the second-opinion TumorSafe v2 branch found strong tumor evidence"
                        f"{ring_note} "
                        f"(v2 tumor probability {float(safety_info['v2_effective_tumor_prob']) * 100:.1f}%)"
                    )
                st.info(
                    "TumorSafe safety net override: the primary pipeline initially leaned NO TUMOR "
                    f"(tumor probability {primary_tp:.1f}%), but {evidence}."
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
            details = {
                "Brain MRI gate probability": round(float(p_brain), 4),
                "Spatial ensemble (PyTorch, 6-view TTA)": {
                    CLASS_DISPLAY[c]: round(float(result["pytorch_probabilities"][c]), 4)
                    for c in bc.CLASSES
                },
                "Keras EfficientNet-B0 (ONNX) blended": (
                    "unavailable - PyTorch ensemble only"
                    if onnx_session is None
                    else (
                        f"primary decision blended at weight {float(calib.get('keras_weight', 0.5)):.2f}; "
                        "overridden by TumorSafe v2 safety net"
                        if safety_info.get("triggered")
                        else f"blended at weight {float(calib.get('keras_weight', 0.5)):.2f}"
                    )
                ),
                "Decision rule": (
                    "argmax of calibrated class probabilities after 50/50 blend; "
                    "TumorSafe second-opinion safety net (existing-weight v2 branch, ring cues, "
                    "and retrained TumorSafe v2 rescue branch) can override a primary NO TUMOR prediction"
                ),
            }
            if safety_info.get("enabled"):
                if not safety_info.get("checked"):
                    details["TumorSafe v2 safety net"] = "not needed (primary prediction was already tumor)"
                else:
                    details["TumorSafe v2 safety net"] = {
                        "triggered": bool(safety_info.get("triggered")),
                        "reason": safety_info.get("reason"),
                        "trigger source": safety_info.get("trigger_source"),
                        "v2 effective tumor probability": round(float(safety_info["v2_effective_tumor_prob"]), 4),
                        "v2 full tumor probability": round(float(safety_info["v2_full_tumor_prob"]), 4),
                        "v2 best quadrant": safety_info["v2_best_quadrant"],
                        "v2 quadrant rescue triggered": bool(safety_info["v2_quadrant_rescue"]),
                        "v2 strongest subtype": safety_info["v2_subtype"],
                        "bright-ring lesion cue detected": bool(safety_info.get("ring_cue_detected")),
                        "dark-rim lesion cue detected": bool(safety_info.get("dark_rim_cue_detected")),
                    }
                    if safety_info.get("dark_rim_cue_detected"):
                        focal_probs = safety_info.get("focal_crop_probabilities") or {}
                        details["TumorSafe dark-rim focal check"] = {
                            "focal crop ratio": safety_info.get("focal_crop_ratio"),
                            "focal tumor probability": (
                                round(float(safety_info["focal_crop_tumor_prob"]), 4)
                                if safety_info.get("focal_crop_tumor_prob") is not None else None
                            ),
                            "focal strongest subtype": safety_info.get("focal_crop_subtype"),
                            "focal probabilities": {
                                CLASS_DISPLAY[c]: round(float(v), 4)
                                for c, v in focal_probs.items()
                            },
                        }
                    if safety_info.get("retrained_checked"):
                        details["TumorSafe retrained v2 rescue branch"] = {
                            "triggered": bool(safety_info.get("retrained_triggered")),
                            "effective tumor probability": round(float(safety_info["retrained_effective_tumor_prob"]), 4),
                            "full tumor probability": round(float(safety_info["retrained_full_tumor_prob"]), 4),
                            "best quadrant": safety_info.get("retrained_best_quadrant"),
                            "quadrant rescue triggered": bool(safety_info.get("retrained_quadrant_rescue")),
                            "strongest subtype": safety_info.get("retrained_subtype"),
                            "probabilities": {
                                CLASS_DISPLAY[c]: round(float(v), 4)
                                for c, v in (safety_info.get("retrained_probabilities") or {}).items()
                            },
                        }
                    if safety_info.get("triggered"):
                        shown_probs = safety_info.get("override_probabilities") or safety_info["v2_probabilities"]
                        details["TumorSafe safety net probabilities"] = {
                            CLASS_DISPLAY[c]: round(float(v), 4)
                            for c, v in shown_probs.items()
                        }
            st.write(details)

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
