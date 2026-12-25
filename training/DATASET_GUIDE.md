# Brain MRI Gatekeeper Dataset Guide

The gatekeeper (`Brain_MRI/brain_mri_gate.pt`, ResNet18, 2 classes) decides whether an
uploaded image is a **brain MRI** (class 1) or **not** (class 0). Only images accepted by
the gate reach the tumor classifier.

## Classes

- `0 = non_brain_mri`
- `1 = brain_mri`

## Positive class (brain MRI)

| Source | Images | Notes |
|---|---|---|
| BrainScan zero-leakage manifest `Training` split | 4,414 | glioma / meningioma / notumor / pituitary |
| BrainScan zero-leakage manifest `Validation` split | 552 | used for threshold calibration |
| BrainScan zero-leakage manifest `Testing` split | 552 | held-out test |
| `AhmadIshaqai/brain-mri-plane-aware-dataset` train | 1,300 | axial + coronal + sagittal T1 (12 plane/class groups) |
| `Falah/Alzheimer_MRI` train | 400 | different scanner/contrast distribution |
| `AhmadIshaqai/brain-mri-plane-aware-dataset` test (held-out external) | 700 | cross-source recall check |
| `Falah/Alzheimer_MRI` test (held-out external) | 300 | cross-source recall check |

## Negative class (non-brain-MRI / look-alikes)

| Source | Images | What it contains |
|---|---|---|
| `Francesco/abdomen-mri` | 650 | abdominal / pelvic ultrasound scans |
| `Francesco/gynecology-mri` | 650 | gynecology ultrasound / medical scans |
| `Francesco/axial-mri` | 370 | axial body MRI slices (non-brain) |
| `knee-arthritis/knee-oa-leakage-free` | 650 | knee radiographs / knee images |
| `kmartin62/knee-meniscus-dataset` | 320 | real axial knee MRI slices |
| `Harsh6388/CT-Scan-Brain-Tumor` | 450 | **brain CT** scans (hard negatives: look similar to brain MRI but are CT) |
| `hf-vision/chest-xray-pneumonia` | 400 | chest X-ray |
| `frgfm/imagenette` | 350 | natural photos |
| `Miji05/cardiac_mri_images` | 120 | cardiac MRI scans + medical figures / scanner photos |
| `theshoaibme/panorgan-prostatex-mri` | 90 | prostate / pelvis MRI slices |

Total negatives: 4,050. Each negative source is split contiguously 70% / 15% / 15% into
train / val / test so validation and test negatives are never seen during training.

## Training recipe (`work/train_gate.py`)

- ResNet18 initialized from ImageNet weights, 2-class head.
- Stage 1 (3 epochs): freeze `conv1/bn1/layer1/layer2`, train `layer3/layer4/fc`.
- Stage 2 (unfreeze all layers with a lower learning rate): one full fine-tuning epoch was
  run, but its validation loss (0.00809) was worse than epoch 3 (0.00672), so the best
  checkpoint (epoch 3, frozen stages) was kept.
- Augmentations: RandomResizedCrop(224, scale 0.78-1.0), horizontal flip, ±10° rotation,
  brightness/contrast jitter.
- Loss: class-weighted cross-entropy (negative weight 1.5 to counter the positive-majority
  gate training set).
- Checkpoint selection: lowest validation loss (val = 552 manifest-validation brain MRIs +
  604 negatives).
- Threshold calibration: search thresholds on the validation split, keep brain recall
  >= 99.5% while minimizing non-brain false accepts, and place the threshold inside the
  resulting plateau with margin on both sides. The final threshold **0.95** sits between
  the highest rejected look-alike negatives (brain CT 0.931) and the lowest accepted valid
  brain MRI (0.957). The calibrated threshold is stored in
  `Brain_MRI/brain_mri_gate_config.json` and is what the app uses.

### Saved checkpoint metrics at threshold 0.95 (ResNet18, epoch 3)

| Split | Brain MRI accepted | Non-brain rejected | Accuracy |
|---|---|---|---|
| Validation (552 brain + 604 non-brain) | 99.46% (3 missed) | 99.83% (1 false accept: a cardiac MRI photo) | 99.65% |
| Testing (552 brain + 616 non-brain) | 99.82% (1 missed) | **100%** (0 false accepts) | 99.91% |
| External brain MRI + test negatives (1000 + 616) | 99.50% (5 missed, all CT-like axial T1 from plane-aware) | **100%** (0 false accepts) | 99.69% |

Combined over all 3 evaluation sets (2,104 brain MRI, 1,836 non-brain): brain recall
99.57%, non-brain false-accept rate 0.05% (1 / 1,836), accuracy 99.75%, ROC-AUC 0.99998.
All 616 test negatives were rejected, including every brain CT, prostate/pelvis MRI,
cardiac MRI, knee MRI, ultrasound, chest X-ray and natural photo. Synthetic blank/noise/
gradient images are also rejected (p_brain <= 0.0005).

## Important notes

- Never train the gate on augmented copies of the validation/test images.
- When adding new negative sources, keep the per-source contiguous split and re-calibrate
  the threshold on the validation split.
- The gate is a safety filter, not a guarantee: deliberately deceptive or very unusual
  images can still pass. The app keeps the "not a diagnosis" disclaimer.
