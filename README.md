# BrainScan AI Pro - Brain MRI Tumor Detection

Streamlit app: **https://varun-ai-applications.streamlit.app/** (Brain MRI page)

The pipeline has three stages:

1. **Brain MRI gatekeeper** (`Brain_MRI/brain_mri_gate.pt` + `Brain_MRI/brain_mri_gate_config.json`)
   - ResNet18 binary classifier (ImageNet normalization, 224x224, 2 classes:
     `non_brain_mri` = 0, `brain_mri` = 1), run before any tumor prediction.
   - **Rejects** anything that is not a brain MRI: other-body MRI (knee, prostate/pelvis,
     cardiac, axial body), other-body ultrasound, knee X-ray, chest X-ray, brain CT,
     natural photos, medical figures/screenshots.
   - **Accepts** brain MRI scans across axial, coronal and sagittal planes and across
     different MRI sources/contrasts.
   - Threshold is calibrated on a held-out validation split; if the gate files are missing
     the app fails closed (no predictions).
2. **Calibrated tumor classifier** (`Brain_MRI/brainscan_core.py`, `Brain_MRI/model_config.json`)
   - Spatial-attention PyTorch ensemble (EfficientNet-B0 + ResNet34, 6-view TTA: full + flip +
     4 overlapping corner views) loaded from Hugging Face
     `Varun1129/Brain-MRI-Tumor-Detection`.
   - Blended 50/50 with the converted Keras EfficientNet-B0 classifier
     `BrainScan_99_Best.keras` (exported to ONNX, `Brain_MRI/brainscan_keras_ensemble.onnx`,
     run with `onnxruntime` - no TensorFlow dependency needed).
   - Per-class log-probability bias `[0.0, -0.5, -0.6, -0.8]` (order: glioma, meningioma,
     notumor, pituitary), tuned on the held-out validation split to reduce tumor -> notumor
     misses and meningioma/pituitary/glioma confusions.
   - Output is explicit: **NO TUMOR DETECTED** or **TUMOR DETECTED - <Glioma | Meningioma |
     Pituitary Tumor>**, with confidence, tumor probability and the four class probabilities.
3. **TumorSafe second-opinion safety net** (`Brain_MRI/model_config.json` ->
   `tumor_safe_safety_net`)
   - Runs only when stage 2 predicts `notumor`, using the **same trained checkpoints** (no
     retraining).
   - Re-preprocesses with aspect-preserving brain crop+pad and brain-masked CLAHE, weights
     EfficientNet-B0 / ResNet34 at 0.90 / 0.10, applies combined-tumor quadrant rescue, and
     can use two complementary ring-lesion cues as corroborating evidence:
     - a bright closed rim with a darker core (`ring_cue`);
     - a closed dark rim with a brighter heterogeneous core (`dark_rim_cue`), which must also
       be supported by a 45% focal crop centred on the cue (`focal_min_tumor_prob` 0.75).
   - Overrides **NO TUMOR** only when the v2 effective tumor probability is >= 0.80 (or >= 0.60
     with a bright-ring cue), or when the dark-rim cue plus focal-crop evidence reaches its
     threshold, **and** neither the v2 subtype nor the focal subtype is pituitary (blocks
     orbital/skull-base false alarms).
   - Examples:
     - a tumor scan with crops/overlays that made the primary pipeline lean `notumor` is
       recovered as **TUMOR DETECTED - Meningioma** (v2 effective tumor probability 85.55%);
     - a heterogeneous dark-rim frontal lesion that full-image v2 scores only 6.28% is
       recovered as **TUMOR DETECTED - Glioma** (focal-crop tumor probability 90.12%).
   - On the cached validation/testing splits the safety net still triggers zero times, so
     accuracy stays 98.91% / 99.28%.

## Quality metrics (zero-leakage BrainScan manifest splits, 552 images each)

| Stage | Split | Accuracy | Tumor -> notumor misses | Notumor -> tumor false alarms | Errors |
|---|---|---|---|---|---|
| Old app: PyTorch TTA only | Validation | 94.93% | 4 / 478 | 4 / 74 | 28 |
| Old app: PyTorch TTA only | Testing | 97.46% | 1 / 478 | 1 / 75 | 14 |
| **New: TTA + Keras ONNX blend + calibrated bias** | Validation | **98.91%** | **1 / 478** | **1 / 74** | **6** |
| **New: TTA + Keras ONNX blend + calibrated bias** | Testing | **99.28%** | **0 / 478** | **0 / 75** | **4** |

Per-class test recall (new pipeline): glioma 99.42%, meningioma 98.73%, notumor 100%,
pituitary 99.33%.

### Gatekeeper metrics at threshold 0.95

ResNet18 (`Brain_MRI/brain_mri_gate.pt`, trained from ImageNet weights on 6,114 brain MRI
and 2,830 non-brain training images; calibrated on the validation split). Test and external
evaluation sets were never used during training or threshold selection.

| Split | Brain MRI accepted (recall) | Non-brain rejected | Accuracy |
|---|---|---|---|
| Validation (552 brain + 604 non-brain) | 99.46% (3 missed) | 99.83% (1 false accept) | 99.65% |
| **Testing (552 brain + 616 non-brain)** | **99.82%** (1 missed) | **100%** (0 false accepts) | **99.91%** |
| External brain MRI + test negatives (1000 + 616) | 99.50% (5 missed) | **100%** (0 false accepts) | 99.69% |

- Combined over all 3 evaluation sets: 2,104 brain MRI accepted 99.57%, 1,836 non-brain
  images falsely accepted 0.05% (1 image), ROC-AUC 0.99998.
- Test negatives cover 10 non-brain sources: abdominal/gynecology ultrasound, axial body
  MRI, knee radiographs, real knee MRI, cardiac MRI, brain CT, chest X-ray, natural photos,
  prostate/pelvis MRI. **All 616 test negatives were rejected** (0 false accepts), including
  every brain CT and other-body MRI.
- Synthetic blank, solid-color, uniform noise, Gaussian noise and gradient images are all
  rejected (`p_brain <= 0.0005`).
- If the gate checkpoint or config is missing, the app refuses to make tumor predictions
  (fail closed).
- End-to-end Streamlit check (AppTest): glioma test scan -> gate passed ->
  **TUMOR DETECTED - Glioma**; notumor test scan -> **NO TUMOR DETECTED**; real knee MRI ->
  **IMAGE REJECTED**.

## Repository layout

- `app.py`, `Home.py`: Streamlit navigation.
- `Brain_MRI/app.py`: Brain MRI page (gate -> tumor classifier -> explicit result).
- `Brain_MRI/brain_mri_gate.py`: gate architecture/preprocessing (`build_gate`,
  `gate_transform`, `validate_image_file`, `check_brain_mri`).
- `Brain_MRI/brain_mri_gate.pt`, `Brain_MRI/brain_mri_gate_config.json`: trained gatekeeper
  weights + calibrated configuration.
- `Brain_MRI/brainscan_core.py`: preprocessing, spatial attention ensemble, TTA,
  Keras-ONNX blending, calibrated decision logic and the TumorSafe safety net
  (bright-ring cue, dark-rim cue and focal-crop corroboration).
- `Brain_MRI/brainscan_keras_ensemble.onnx`: converted Keras EfficientNet-B0 classifier.
- `Brain_MRI/model_config.json`: ensemble weights, calibration settings and
  `tumor_safe_safety_net` thresholds.
- `training/train_brain_mri_gate.py`, `training/DATASET_GUIDE.md`: gate training script and
  dataset documentation.

## Requirements

See root `requirements.txt` (installed by Streamlit Community Cloud): adds `onnxruntime` for
TF-free Keras-model inference.

## Disclaimer

Research prototype only. Not a medical diagnosis. Always consult a qualified radiologist.
