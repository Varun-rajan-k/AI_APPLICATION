
# Dataset preparation for the brain-MRI input gate

Create these folders:

```text
dataset/
  train/
    non_brain_mri/
    brain_mri/
  val/
    non_brain_mri/
    brain_mri/
  test/
    non_brain_mri/
    brain_mri/
```

## Positive class: `brain_mri`
Use genuine brain MRI images across:
- Axial, coronal and sagittal views
- T1, T1ce, T2 and FLAIR where available
- Tumor and no-tumor scans
- Different scanners, hospitals, resolutions and contrast levels
- Tumors at center and all peripheral/corner locations

## Negative class: `non_brain_mri`
Include hard negatives, not just ordinary photos:
- Knee, spine, shoulder and other body-part MRI
- CT, X-ray, ultrasound and PET images
- Brain diagrams, illustrations and screenshots
- Walnut/cauliflower/objects and textures that resemble anatomy
- Human/animal photos and unrelated natural images
- Blank, corrupted, heavily edited and non-diagnostic images

## Critical split rules
- Split by patient/person/source BEFORE creating image-level splits.
- Never place slices from one patient in multiple splits.
- Keep a separate challenge set of unseen sources and brain-like hard negatives.
- Record source, modality, plane, sequence and patient-group identifiers.
- Obtain data with appropriate permissions and follow privacy rules.

A binary gate is not a mathematical guarantee. Evaluate false-accept rate on hard negatives
and false-reject rate on real brain MRI. Choose the operating threshold from validation
data, then report final results once on a locked test set.
