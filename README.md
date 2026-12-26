# BrainScan AI Pro - Brain MRI Tumor Detection

Streamlit app: **https://varun-ai-applications.streamlit.app/** (Brain MRI page)

Pipeline version: **v5 (TumorSafe retrained rescue + ring-cue safety net)**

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
   `tumor_safe_safety_net` and `retrained_tumor_safe`)
   - Runs only when stage 2 predicts `notumor`.

   **a) Same-checkpoint v2 branch + ring cues (v4)**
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

   **b) Retrained TumorSafe v2 rescue branch (v5, from `BrainScan_AI_Pro`)**
   - Uses the new retrained checkpoints shipped in `Brain_MRI/`:
     `best_effnet_tumorsafe_v2.pt` (20.3 MB) and `best_resnet_tumorsafe_v2.pt` (86.9 MB).
     They were fine-tuned on the zero-leakage 4,414-image training split with asymmetric
     false-negative loss, then calibrated only on the 552-image validation split.
   - Runs as a final rescue only if the primary predicted `notumor` **and** (a) did not
     already override. Uses the same v2 preprocessing, 6-view TTA with 0.72 quadrants,
     0.75 / 0.25 EffNet / ResNet weights and combined-tumor quadrant rescue.
   - Overrides **NO TUMOR** only when the retrained v2 effective tumor probability is
     >= 0.80 and its strongest subtype is not pituitary. The threshold was selected on the
     validation split as the lowest tested value that recovers the missed validation tumor
     without adding any healthy override; the test split was not used for tuning.
   - Why a rescue branch and not a drop-in replacement: used with its own 0.18 tumor gate as
     a standalone pipeline, the retrained ensemble reaches 100% tumor recall but only 95.47%
     validation accuracy (10 healthy false alarms) and 98.01% test accuracy (4 healthy false
     alarms). At the deployed 0.80 rescue threshold it keeps the calibrated primary's
     specificity while closing its last validation tumor miss.
   - Examples:
     - a tumor scan with crops/overlays that made the primary pipeline lean `notumor` is
       recovered as **TUMOR DETECTED - Meningioma** (same-checkpoint v2 effective tumor
       probability 85.55%);
     - a heterogeneous dark-rim frontal lesion that full-image v2 scores only 6.28% is
       recovered as **TUMOR DETECTED - Glioma** (focal-crop tumor probability 90.12%);
     - validation `Te-gl_318.jpg` (true glioma, primary leaned `notumor`) is recovered as
       **TUMOR DETECTED - Meningioma** by the retrained rescue branch in the offline
       pipeline-level audit (effective tumor probability 86.25%, best quadrant 95.13%; the
       subtype is still swapped, so the tumor is caught but the category is wrong). **Caveat:**
       this is a low-resolution 197x229 scan and the live gatekeeper only scores it
       `p_brain = 0.8036` (below the 0.95 threshold), so the live app shows **IMAGE REJECTED**
       rather than a tumor result for this specific image. The v5 rescue benefit for
       `Te-gl_318.jpg` is therefore pipeline-level only; live uploads (new scan and ring
       screenshot) pass the gate at 100% and are handled by the existing v4/v2 branches.

## Quality metrics (zero-leakage BrainScan manifest splits, 552 images each)

| Stage | Split | Accuracy | Tumor -> notumor misses | Notumor -> tumor false alarms | Errors |
|---|---|---|---|---|---|
| Old app: PyTorch TTA only | Validation | 94.93% | 4 / 478 | 4 / 74 | 28 |
| Old app: PyTorch TTA only | Testing | 97.46% | 1 / 477 | 1 / 75 | 14 |
| Deployed primary: TTA + Keras ONNX blend + calibrated bias | Validation | 98.91% | 1 / 478 | 1 / 74 | 6 |
| Deployed primary: TTA + Keras ONNX blend + calibrated bias | Testing | 99.28% | 0 / 477 | 0 / 75 | 4 |
| **v5: primary + TumorSafe rescue branches** | Validation | **98.91%** | **0 / 478** | **1 / 74** | **6** |
| **v5: primary + TumorSafe rescue branches** | Testing | **99.28%** | **0 / 477** | **0 / 75** | **4** |
| **v5 combined** | **Validation + Testing (1,104)** | **99.09%** | **0 / 955** | **1 / 149** | **10** |

- v5 combined macro F1: **99.16%**. Per-class combined recall: glioma 99.42%,
  meningioma 98.09%, notumor 99.33%, pituitary 99.67%.
- All 10 remaining errors are 9 tumor-subtype swaps (tumor still detected) and 1 healthy scan
  flagged as tumor on validation (`Tr-no_261.jpg`). There are **zero tumor -> notumor misses**
  on the full validation + test audit (955 / 955 tumors detected).
- Safety-net overrides on the audit: exactly one (validation `Te-gl_318.jpg` via the retrained
  branch); zero on test. The existing v4 branch still triggers zero times on val/test.
- Gate caveat: `Te-gl_318.jpg` is rejected live by the 0.95 gatekeeper (`p_brain = 0.8036`).
  The threshold was not lowered because `0.80` would also accept a test brain CT
  (`p_brain = 0.931`), adding a false accept on test/external (0 -> 1 / 616 each; validation
  healthy false accepts unchanged at 1 / 604). The rescue is verified pipeline-level; the
  live app behaviour for this low-resolution scan is still reject-before-predict.
- Audit script: `work/validate_v5.py`; cached results: `work/validation_v5.json`.
- Retrained branch standalone comparison (not used as the primary): validation accuracy
  95.47% (0 missed tumors, 10 / 74 healthy false alarms), test accuracy 98.01% (0 missed
  tumors, 4 / 75 healthy false alarms); plain argmax without the 0.18 gate is 98.19% test
  accuracy with 1 missed tumor.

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
- The 0.95 threshold misses 3 validation brain MRIs (including the low-resolution glioma
  `Te-gl_318.jpg`, `p_brain = 0.8036`); lowering it to 0.80 would also accept validation
  healthy brain `Tr-no_520.jpg` (`p_brain = 0.8226`) and external `00206_Meningioma_Axial_T1.jpg`
  (`p_brain = 0.8645`), but it would also let one test brain CT through (`00446.jpg`,
  `p_brain = 0.931`), adding a false accept on test and external (0 -> 1 / 616 each). The
  calibrated 0.95 threshold is kept; gate misses remain a documented limitation.
- Synthetic blank, solid-color, uniform noise, Gaussian noise and gradient images are all
  rejected (`p_brain <= 0.0005`).
- If the gate checkpoint or config is missing, the app refuses to make tumor predictions
  (fail closed).
- End-to-end Streamlit check (AppTest): glioma test scan -> gate passed ->
  **TUMOR DETECTED - Glioma**; notumor test scan -> **NO TUMOR DETECTED**; real knee MRI ->
  **IMAGE REJECTED**.

## Repository layout

- `app.py`, `Home.py`: Streamlit navigation.
- `Brain_MRI/app.py`: Brain MRI page (gate -> tumor classifier -> TumorSafe safety net ->
  explicit result).
- `Brain_MRI/brain_mri_gate.py`: gate architecture/preprocessing (`build_gate`,
  `gate_transform`, `validate_image_file`, `check_brain_mri`).
- `Brain_MRI/brain_mri_gate.pt`, `Brain_MRI/brain_mri_gate_config.json`: trained gatekeeper
  weights + calibrated configuration.
- `Brain_MRI/brainscan_core.py`: preprocessing, spatial attention ensemble, TTA,
  Keras-ONNX blending, calibrated decision logic and the TumorSafe safety net
  (bright-ring cue, dark-rim cue, focal-crop corroboration, and retrained v2 rescue).
- `Brain_MRI/best_effnet_tumorsafe_v2.pt`, `Brain_MRI/best_resnet_tumorsafe_v2.pt`:
  retrained TumorSafe v2 checkpoints used by the v5 rescue branch.
- `Brain_MRI/brainscan_keras_ensemble.onnx`: converted Keras EfficientNet-B0 classifier.
- `Brain_MRI/model_config.json`: ensemble weights, calibration settings,
  `tumor_safe_safety_net` thresholds and the `retrained_tumor_safe` rescue configuration.
- `training/train_brain_mri_gate.py`, `training/DATASET_GUIDE.md`: gate training script and
  dataset documentation.

## Requirements

See root `requirements.txt` (installed by Streamlit Community Cloud): adds `onnxruntime` for
TF-free Keras-model inference.

## Disclaimer

Research prototype only. Not a medical diagnosis. Always consult a qualified radiologist.
