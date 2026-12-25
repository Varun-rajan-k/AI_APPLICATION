# BrainScan AI Pro - Brain MRI Tumor Detection

Pipeline:

1. **Brain MRI gatekeeper** (`brain_mri_gate.pt` + `brain_mri_gate_config.json`, ResNet18):
   accepts only brain MRI scans (axial/coronal/sagittal). Rejects other-body MRI, ultrasound,
   X-ray, brain CT, photos, figures and non-image files. Calibrated threshold = 0.95.
2. **Tumor classifier**: spatial-attention PyTorch ensemble (EfficientNet-B0 + ResNet34,
   6-view TTA, weights loaded from Hugging Face `Varun1129/Brain-MRI-Tumor-Detection`)
   blended 50/50 with the converted Keras EfficientNet-B0 classifier
   (`brainscan_keras_ensemble.onnx`, run with `onnxruntime`), followed by validation-calibrated
   per-class log-probability biases `[0.0, -0.5, -0.6, -0.8]` for
   `[glioma, meningioma, notumor, pituitary]`.

Output: **NO TUMOR DETECTED** or **TUMOR DETECTED - Glioma / Meningioma / Pituitary Tumor**
with confidence, tumor probability and all four class probabilities.

Held-out zero-leakage evaluation (552 validation / 552 test images):

| Pipeline | Validation acc | Test acc | Test tumor -> notumor misses | Test notumor -> tumor false alarms |
|---|---|---|---|---|
| Old PyTorch TTA only | 94.93% | 97.46% | 1 / 478 | 1 / 75 |
| **Current: TTA + Keras ONNX blend + calibrated bias** | **98.91%** | **99.28%** | **0 / 478** | **0 / 75** |

Gatekeeper evaluation at threshold 0.95: validation recall 99.46%,
test recall 99.82% (1 missed / 552), held-out external brain MRI recall 99.50%
(1000 images); non-brain false-accept rate 0.16% validation (1 / 604), **0% test
(0 / 616)**, 0% external test negatives. See `../README.md` and
`../training/DATASET_GUIDE.md` for details.

Files:

- `app.py` - Streamlit page.
- `brain_mri_gate.py`, `brain_mri_gate.pt`, `brain_mri_gate_config.json` - input gate.
- `brainscan_core.py`, `model_config.json` - preprocessing, ensemble/TTA, blending and
  calibrated decision logic.
- `brainscan_keras_ensemble.onnx` - converted Keras EfficientNet-B0 classifier
  (from `Varun1129/Brain-MRI-Tumor-Detection/BrainScan_99_Best.keras`).
- `class_names.json` - class order.

Research prototype only; not a medical diagnosis.
