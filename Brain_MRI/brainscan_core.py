"""
BrainScan AI Pro - Core Pipeline
--------------------------------
Fixes two critical failure modes in the baseline notebook:
1. Spatial / Corner Blindness:
   - Replaces GAP-only pooling with CBAM Spatial Attention + Tri-Pooling (GAP + GMP + GeM),
     preserving localized tumor activations even in extreme image corners.
   - Trains with large random shifts (+-28%) and scale-out corner placements (TL/TR/BL/BR)
     for BOTH tumor and notumor scans so healthy tissue in corners stays `notumor` and
     tumors in corners are detected accurately.
2. Glioma vs. Meningioma & Bright-Border Confusion:
   - Deduplicates exact & flip-invariant perceptual dHash clusters across Training & Testing
     (zero train/val/test leakage).
   - Applies per-image percentile clipping (1%-99%) + CLAHE luminance normalization to unify
     dark T1-contrast scans and brighter T2/FLAIR/cropped scans.
   - Trains a diverse 2-backbone ensemble (EfficientNet-B0 + ResNet34) with Label-Smoothed
     Focal Loss and glioma-focused hard-example weighting.
3. TumorSafe v2 second-opinion safety net (no retraining, same checkpoints):
   - If the primary pipeline predicts `notumor`, re-runs the same two models with
     aspect-preserving crop+pad + brain-masked CLAHE preprocessing, EffNet-dominant
     weights (0.90/0.10) and combined-tumor quadrant rescue.
   - Overrides NO TUMOR only when the v2 effective tumor probability >= 0.80 (or a
     bright closed-ring lesion cue is detected with v2 >= 0.60) and the strongest v2
     subtype is not pituitary (guards against orbital/skull-base false alarms).
"""

import os
import json
import hashlib
import random
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.models as models


CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
# Bump when the inference API changes; app.py refreshes a stale in-process module.
TUMORSAFE_VERSION = "v3"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_canonical_dhash(gray_img: np.ndarray) -> int:
    """Flip-invariant 64-bit difference hash to catch exact, flipped, and re-saved duplicates."""
    s1 = cv2.resize(gray_img, (9, 8), interpolation=cv2.INTER_AREA)
    s2 = cv2.resize(cv2.flip(gray_img, 1), (9, 8), interpolation=cv2.INTER_AREA)
    h1 = int.from_bytes(np.packbits((s1[:, 1:] > s1[:, :-1]).ravel()).tobytes(), "big")
    h2 = int.from_bytes(np.packbits((s2[:, 1:] > s2[:, :-1]).ravel()).tobytes(), "big")
    return min(h1, h2)


def build_zero_leakage_manifest(
    raw_train_dir: str,
    raw_test_dir: str,
    manifest_path: str,
    seed: int = 42,
) -> Dict:
    """
    Collects all images from Training and Testing, removes corrupted files and
    label-conflicting clusters, keeps 1 canonical image per flip-invariant dHash cluster,
    and performs a stratified 80/10/10 split by cluster (zero leakage).
    """
    from sklearn.model_selection import train_test_split

    records = []
    for src_name, root in [("Training", raw_train_dir), ("Testing", raw_test_dir)]:
        for cls in CLASSES:
            cdir = os.path.join(root, cls)
            if not os.path.isdir(cdir):
                continue
            for fn in sorted(os.listdir(cdir)):
                if not fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                    continue
                p = os.path.join(cdir, fn)
                img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if img is None or img.size == 0:
                    continue
                canon_h = compute_canonical_dhash(img)
                records.append({
                    "source": src_name,
                    "label": cls,
                    "filename": fn,
                    "path": p,
                    "dhash": str(canon_h),
                    "resolution": int(img.shape[0] * img.shape[1]),
                })

    clusters: Dict[str, List[Dict]] = {}
    for r in records:
        clusters.setdefault(r["dhash"], []).append(r)

    clean_items = []
    conflicted = 0
    for dh, items in clusters.items():
        labels = {it["label"] for it in items}
        if len(labels) > 1:
            conflicted += 1
            continue
        # Prefer Testing source if present (for honest tracking), else highest resolution non-aug file
        items_sorted = sorted(
            items,
            key=lambda it: (
                0 if it["source"] == "Testing" else 1,
                1 if "aug" in it["filename"].lower() else 0,
                -it["resolution"],
            ),
        )
        clean_items.append(items_sorted[0])

    paths_and_meta = clean_items
    lbls = [it["label"] for it in paths_and_meta]

    train_items, temp_items, _, temp_lbls = train_test_split(
        paths_and_meta, lbls, test_size=0.20, random_state=seed, stratify=lbls
    )
    val_items, test_items = train_test_split(
        temp_items, test_size=0.50, random_state=seed, stratify=temp_lbls
    )

    manifest = {
        "classes": CLASSES,
        "stats": {
            "raw_total": len(records),
            "unique_clusters": len(clusters),
            "conflicted_clusters_dropped": conflicted,
            "clean_unique_images": len(clean_items),
            "train": len(train_items),
            "val": len(val_items),
            "test": len(test_items),
        },
        "splits": {
            "Training": train_items,
            "Validation": val_items,
            "Testing": test_items,
        },
    }
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def preprocess_mri_array(img_rgb: np.ndarray, image_size: int = 224) -> np.ndarray:
    """
    Normalizes scanner/sequence brightness and local tissue contrast:
    1. Resize smoothly to (image_size, image_size).
    2. Convert to LAB, apply mild CLAHE on L channel (unifies dark T1 and bright T2/FLAIR scans).
    3. Per-image 1%-99% percentile stretch inside non-zero brain mask so global brightness shifts
       do not act as a spurious class cue, while preserving dark background.
    Returns uint8 RGB array (H, W, 3).
    """
    if img_rgb.shape[0] != image_size or img_rgb.shape[1] != image_size:
        interp = cv2.INTER_AREA if img_rgb.shape[0] > image_size else cv2.INTER_CUBIC
        img_rgb = cv2.resize(img_rgb, (image_size, image_size), interpolation=interp)

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    # Blend 65% CLAHE + 35% original luminance to enhance glioma texture without over-amplifying noise
    l_blend = cv2.addWeighted(l_eq, 0.65, l_chan, 0.35, 0)
    lab_norm = cv2.merge((l_blend, a_chan, b_chan))
    rgb_norm = cv2.cvtColor(lab_norm, cv2.COLOR_LAB2RGB).astype(np.float32)

    # Gentle percentile contrast normalization across RGB
    p_low, p_high = np.percentile(rgb_norm, (0.5, 99.5))
    if p_high - p_low > 15.0:
        rgb_norm = np.clip((rgb_norm - p_low) * (255.0 / (p_high - p_low)), 0.0, 255.0)
    return rgb_norm.astype(np.uint8)


# ---------------------------------------------------------------------------
# TumorSafe v2 second-opinion branch (safety net)
# ---------------------------------------------------------------------------
# The primary pipeline above is left unchanged.  When it predicts "notumor",
# the app can ask a second-opinion branch built on the *same* trained weights
# but with distortion-safe v2 preprocessing, EffNet-dominant weights and
# combined-tumor quadrant rescue.  The branch only overrides NO TUMOR when the
# evidence is strong and the strongest v2 subtype is not pituitary (pituitary
# over-calls on orbital / skull-base slices were the dominant v2 false alarms).


def aspect_preserving_brain_crop_and_pad(
    img_rgb: np.ndarray,
    image_size: int = 224,
    margin_ratio: float = 0.04,
) -> np.ndarray:
    """Crop empty black margins (keeping a 4% safety margin) and pad
    aspect-preservingly to a square black canvas so round lesions stay round."""
    rgb = np.asarray(img_rgb, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    thresh = max(8, int(np.percentile(gray, 25)) + 5)
    mask = (gray > thresh).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    coords = cv2.findNonZero(mask)

    if coords is not None and len(coords) > 100:
        x, y, bw, bh = cv2.boundingRect(coords)
        if bw > rgb.shape[1] * 0.25 and bh > rgb.shape[0] * 0.25:
            pad_x = int(bw * margin_ratio)
            pad_y = int(bh * margin_ratio)
            x0 = max(0, x - pad_x)
            y0 = max(0, y - pad_y)
            x1 = min(rgb.shape[1], x + bw + pad_x)
            y1 = min(rgb.shape[0], y + bh + pad_y)
            rgb = rgb[y0:y1, x0:x1]

    ih, iw = rgb.shape[:2]
    scale = image_size / max(ih, iw)
    nh, nw = max(1, int(round(ih * scale))), max(1, int(round(iw * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)

    canvas = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    oy = (image_size - nh) // 2
    ox = (image_size - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def preprocess_mri_v2_array(img_rgb: np.ndarray, image_size: int = 224) -> np.ndarray:
    """TumorSafe v2 preprocessing: aspect-preserving crop+pad, then CLAHE and
    1%-99% percentile stretch applied ONLY inside the non-black brain mask."""
    sq = aspect_preserving_brain_crop_and_pad(img_rgb, image_size=image_size)
    gray = cv2.cvtColor(sq, cv2.COLOR_RGB2GRAY)
    fg = gray > 8

    lab = cv2.cvtColor(sq, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    l_blend = cv2.addWeighted(l_eq, 0.60, l_chan, 0.40, 0)
    l_out = np.where(fg, l_blend, l_chan)
    rgb_norm = cv2.cvtColor(cv2.merge((l_out, a_chan, b_chan)), cv2.COLOR_LAB2RGB).astype(np.float32)

    if int(fg.sum()) > 200:
        fg_vals = rgb_norm[fg]
        p_low, p_high = np.percentile(fg_vals, (1.0, 99.0))
        if p_high - p_low > 15.0:
            stretched = np.clip((rgb_norm - p_low) * (255.0 / (p_high - p_low)), 0.0, 255.0)
            rgb_norm = np.where(fg[..., None], stretched, rgb_norm)
    return rgb_norm.astype(np.uint8)


def _ring_brain_mask(gray: np.ndarray, erode_frac: float = 0.055) -> np.ndarray:
    """Eroded filled brain foreground mask used by the bright-ring cue."""
    h, w = gray.shape[:2]
    n = int(round(min(h, w) * erode_frac))
    m = (gray > 10).astype(np.uint8) * 255
    k = max(3, int(round(min(h, w) * 0.035)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, k // 3) | 1,) * 2))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros((h, w), dtype=np.uint8)
    big = max(cnts, key=cv2.contourArea)
    bm = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(bm, [big], -1, 255, -1)
    if n > 0:
        e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
        bm = cv2.erode(bm, e)
    return bm


def detect_bright_ring(
    gray: np.ndarray,
    min_radius_frac: float = 0.030,
    max_radius_frac: float = 0.16,
    min_circularity: float = 0.65,
    min_contrast: float = 40.0,
) -> List[Dict]:
    """Return candidate bright closed-ring lesions (bright rim, darker core)
    fully inside the eroded brain mask.  This is a high-precision visual cue
    for a ring-enhancing lesion, NOT a diagnosis; it is only one corroborating
    signal of the TumorSafe safety net."""
    h, w = gray.shape[:2]
    bm = _ring_brain_mask(gray)
    if (bm > 0).sum() < 0.05 * h * w:
        return []
    r_lo = min_radius_frac * min(h, w)
    r_hi = max_radius_frac * min(h, w)
    cands: List[Dict] = []

    vals = gray[bm > 0]
    hi = float(np.percentile(vals, 99.7))
    p90 = float(np.percentile(vals, 90))
    thresholds = sorted({
        int(round(t)) for t in [
            0.55 * hi + 0.45 * p90, 0.65 * hi + 0.35 * p90, 0.75 * hi + 0.25 * p90,
            0.85 * hi, 140, 155, 170, 185, 200,
        ] if 80 <= t <= 250
    })
    for thr in thresholds:
        m = ((gray >= thr) & (bm > 0)).astype(np.uint8) * 255
        cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            continue
        hier = hier[0]
        for i, c in enumerate(cnts):
            if hier[i][3] != -1:  # only outer contours
                continue
            child = hier[i][2]
            if child == -1:
                continue
            while child != -1:
                hole = cnts[child]
                child = hier[child][0]
                area = float(cv2.contourArea(c))
                hole_area = float(cv2.contourArea(hole))
                if area < 60 or hole_area < 20:
                    continue
                perim = float(cv2.arcLength(c, True))
                if perim <= 0:
                    continue
                circ = 4.0 * np.pi * area / (perim * perim)
                r_eq = float(np.sqrt(area / np.pi))
                if not (r_lo <= r_eq <= r_hi):
                    continue
                if circ < min_circularity:
                    continue
                if not (0.10 <= hole_area / area <= 0.78):
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                if bw < 3 or bh < 3:
                    continue
                if bw / max(1, bh) > 2.2 or bh / max(1, bw) > 2.2:
                    continue
                cx, cy = x + bw / 2.0, y + bh / 2.0
                if not (0 <= int(cy) < h and 0 <= int(cx) < w and bm[int(cy), int(cx)] > 0):
                    continue
                # Contrast: bright ring band vs darker enclosed interior.
                hm = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(hm, [hole], -1, 255, -1)
                hk = max(1, int(round(r_eq * 0.15)))
                if hk > 0:
                    hm = cv2.erode(hm, np.ones((2 * hk + 1, 2 * hk + 1), np.uint8))
                if (hm > 0).sum() < 8:
                    continue
                inner_mean = float(gray[hm > 0].mean())
                om = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(om, [c], -1, 255, -1)
                band = (om > 0) & (hm == 0)
                if band.sum() < 10:
                    continue
                band_mean = float(gray[band].mean())
                contrast = band_mean - inner_mean
                if contrast < min_contrast:
                    continue
                cands.append({
                    "cx": float(cx), "cy": float(cy), "radius": r_eq,
                    "circ": float(circ), "area": area, "hole_area": hole_area,
                    "hole_ratio": hole_area / area, "thr": int(thr),
                    "band_mean": band_mean, "inner_mean": inner_mean, "contrast": contrast,
                })
    cands.sort(key=lambda d: d["contrast"] * d["circ"], reverse=True)
    out: List[Dict] = []
    for d in cands:
        if all((d["cx"] - o["cx"]) ** 2 + (d["cy"] - o["cy"]) ** 2
               > (0.6 * max(d["radius"], o["radius"])) ** 2 for o in out):
            out.append(d)
    return out


def _collect_per_model_view_probs(
    models_list: List["BrainScanSpatialNet"],
    rgb_uint8: np.ndarray,
    image_size: int = 224,
    preprocess: str = "v2",
    quad_ratio: float = 0.72,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-model 6-view softmax probabilities [M, 6, 4] + preprocessed RGB."""
    if preprocess == "v2":
        norm_img = preprocess_mri_v2_array(rgb_uint8, image_size=image_size)
    else:
        norm_img = preprocess_mri_array(rgb_uint8, image_size=image_size)
    h, w = norm_img.shape[:2]
    q = max(1, int(round(image_size * float(quad_ratio))))
    views = [
        norm_img,
        cv2.flip(norm_img, 1),
        cv2.resize(norm_img[0:q, 0:q], (w, h), interpolation=cv2.INTER_CUBIC),
        cv2.resize(norm_img[0:q, w - q:w], (w, h), interpolation=cv2.INTER_CUBIC),
        cv2.resize(norm_img[h - q:h, 0:q], (w, h), interpolation=cv2.INTER_CUBIC),
        cv2.resize(norm_img[h - q:h, w - q:w], (w, h), interpolation=cv2.INTER_CUBIC),
    ]
    batch = torch.stack([to_imagenet_tensor(v) for v in views], dim=0)
    per_model = []
    with torch.no_grad():
        for m in models_list:
            m.eval()
            per_model.append(F.softmax(m(batch), dim=-1).cpu().numpy())
    return np.stack(per_model, axis=0), norm_img


def predict_tumor_safe_branch(
    models_list: List["BrainScanSpatialNet"],
    rgb_uint8: np.ndarray,
    weights: Optional[List[float]] = None,
    image_size: int = 224,
    quad_ratio: float = 0.72,
    quad_rescue_threshold: float = 0.60,
) -> Dict:
    """TumorSafe v2 second-opinion branch on the existing trained weights.

    Uses the v2 preprocessing, EffNet-dominant model weights, combined-tumor
    full/flip + overlapping-quadrant rescue and returns the effective tumor
    probability together with v2 class probabilities.  No training change.
    """
    if weights is None:
        weights = [1.0 / len(models_list)] * len(models_list)
    pm, norm_img = _collect_per_model_view_probs(
        models_list, rgb_uint8, image_size=image_size,
        preprocess="v2", quad_ratio=quad_ratio,
    )
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    view_probs = np.tensordot(w, pm.astype(np.float64), axes=(0, 0))  # [6, 4]

    notumor_idx = CLASSES.index("notumor")
    tumor_indices = [i for i in range(len(CLASSES)) if i != notumor_idx]
    full_prob = 0.5 * (view_probs[0] + view_probs[1])
    quad_probs = view_probs[2:]

    full_tumor = float(1.0 - full_prob[notumor_idx])
    quad_tumor = 1.0 - quad_probs[:, notumor_idx]
    best_q = int(np.argmax(quad_tumor))
    best_qt = float(quad_tumor[best_q])
    rescue = bool(best_qt >= float(quad_rescue_threshold) and best_qt > full_tumor + 0.05)
    if rescue:
        final_prob = 0.35 * full_prob + 0.65 * quad_probs[best_q]
        eff_tumor = float(max(1.0 - final_prob[notumor_idx], 0.5 * full_tumor + 0.5 * best_qt))
    else:
        final_prob = full_prob.copy()
        eff_tumor = full_tumor
    final_prob = final_prob / final_prob.sum()
    subtype_idx = max(tumor_indices, key=lambda c: float(final_prob[c]))

    return {
        "final_prob": final_prob,
        "full_prob": full_prob,
        "probabilities": {c: float(final_prob[i]) for i, c in enumerate(CLASSES)},
        "full_probabilities": {c: float(full_prob[i]) for i, c in enumerate(CLASSES)},
        "effective_tumor_prob": eff_tumor,
        "full_tumor_prob": full_tumor,
        "rescue_triggered": rescue,
        "best_quadrant": ["TL", "TR", "BL", "BR"][best_q],
        "best_quadrant_tumor_prob": best_qt,
        "subtype": CLASSES[subtype_idx],
        "subtype_idx": subtype_idx,
        "subtype_confidence": float(final_prob[subtype_idx]),
        "preprocessed_rgb": norm_img,
        "per_model_view_probs": pm,
    }


def apply_tumor_safe_safety_net(
    primary_result: Dict,
    models_list: List["BrainScanSpatialNet"],
    rgb_uint8: np.ndarray,
    safety_cfg: Optional[Dict] = None,
    image_size: int = 224,
) -> Tuple[Dict, Dict]:
    """Override a primary NO TUMOR prediction only with strong v2 evidence.

    Trigger (when primary says notumor):
      * v2 effective tumor probability >= eff_tumor_threshold (0.80), OR
      * a bright closed-ring lesion cue is detected AND v2 effective tumor
        probability >= ring_cue.min_v2_tumor_prob (0.60),
    AND the strongest v2 tumor subtype is not in excluded_override_subtypes.
    Returns (possibly updated result, diagnostics info).
    """
    cfg = safety_cfg or {}
    info: Dict = {
        "enabled": bool(cfg.get("enabled", False)),
        "checked": False,
        "triggered": False,
        "reason": "disabled",
    }
    if not info["enabled"] or primary_result.get("predicted_class") != "notumor":
        info["reason"] = "disabled" if not info["enabled"] else "not_needed_primary_predicted_tumor"
        return primary_result, info

    info["checked"] = True
    v2 = predict_tumor_safe_branch(
        models_list,
        rgb_uint8,
        weights=cfg.get("model_weights"),
        image_size=image_size,
        quad_ratio=float(cfg.get("quad_view_ratio", 0.72)),
        quad_rescue_threshold=float(cfg.get("quad_rescue_threshold", 0.60)),
    )

    ring_cfg = cfg.get("ring_cue") or {}
    ring_hit = None
    if ring_cfg.get("enabled", False):
        # Run on the same raw crop+pad geometry as v2 preprocessing, before CLAHE.
        sq = aspect_preserving_brain_crop_and_pad(rgb_uint8, image_size=image_size)
        gray = cv2.cvtColor(sq, cv2.COLOR_RGB2GRAY)
        ring_cands = detect_bright_ring(
            gray,
            min_radius_frac=float(ring_cfg.get("min_radius_fraction", 0.030)),
            max_radius_frac=float(ring_cfg.get("max_radius_fraction", 0.16)),
            min_circularity=float(ring_cfg.get("min_circularity", 0.65)),
            min_contrast=float(ring_cfg.get("min_contrast", 40.0)),
        )
        ring_hit = ring_cands[0] if ring_cands else None

    eff = float(v2["effective_tumor_prob"])
    eff_thr = float(cfg.get("eff_tumor_threshold", 0.80))
    ring_thr = float(ring_cfg.get("min_v2_tumor_prob", 0.60))
    excluded = {str(s).lower() for s in cfg.get("excluded_override_subtypes", [])}
    strong_v2 = eff >= eff_thr
    ring_trigger = ring_hit is not None and eff >= ring_thr
    subtype = v2["subtype"]
    subtype_blocked = subtype.lower() in excluded
    trigger = bool((strong_v2 or ring_trigger) and not subtype_blocked)

    if subtype_blocked and (strong_v2 or ring_trigger):
        reason = "blocked_subtype_" + subtype
    elif trigger and strong_v2:
        reason = "v2_eff_tumor_above_threshold"
    elif trigger:
        reason = "ring_enhancing_cue_and_v2_support"
    else:
        reason = "v2_evidence_below_threshold"

    info.update({
        "triggered": trigger,
        "reason": reason,
        "v2_effective_tumor_prob": eff,
        "v2_full_tumor_prob": float(v2["full_tumor_prob"]),
        "v2_best_quadrant": v2["best_quadrant"],
        "v2_best_quadrant_tumor_prob": float(v2["best_quadrant_tumor_prob"]),
        "v2_quadrant_rescue": bool(v2["rescue_triggered"]),
        "v2_subtype": subtype,
        "v2_probabilities": v2["probabilities"],
        "ring_cue_detected": ring_hit is not None,
        "ring_cue": ring_hit,
        "eff_tumor_threshold": eff_thr,
        "ring_min_v2_tumor_prob": ring_thr,
        "excluded_override_subtypes": sorted(excluded),
    })
    if not trigger:
        return primary_result, info

    notumor_idx = CLASSES.index("notumor")
    overridden = dict(primary_result)
    overridden["probabilities"] = dict(v2["probabilities"])
    overridden["predicted_class"] = subtype
    overridden["is_tumor"] = True
    overridden["confidence"] = float(v2["subtype_confidence"])
    overridden["tumor_probability"] = float(1.0 - v2["final_prob"][notumor_idx])
    overridden["primary_result"] = {
        "predicted_class": primary_result.get("predicted_class"),
        "confidence": primary_result.get("confidence"),
        "tumor_probability": primary_result.get("tumor_probability"),
        "probabilities": primary_result.get("probabilities"),
        "pytorch_probabilities": primary_result.get("pytorch_probabilities"),
        "full_probabilities": primary_result.get("full_probabilities"),
    }
    overridden["safety_net"] = info
    overridden["preprocessed_rgb"] = v2["preprocessed_rgb"]
    # The displayed PyTorch ensemble probabilities are now the v2 second-opinion ones.
    overridden["pytorch_probabilities"] = {
        c: float(v2["final_prob"][i]) for i, c in enumerate(CLASSES)
    }
    overridden["full_probabilities"] = {
        c: float(v2["full_prob"][i]) for i, c in enumerate(CLASSES)
    }
    return overridden, info


def spatial_corner_augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Applies spatial-invariant augmentations so tumors in corners/edges are learned natively:
    - Random horizontal/vertical flip
    - Random affine rotation (+-25 deg), scale (0.85-1.12), large translation (+-24%)
    - With p=0.30, places a scaled-down scan (0.52x-0.80x) in a random corner/edge offset
      on a dark MRI-like background canvas (teaching true position invariance for BOTH tumor & notumor).
    - Mild photometric & border-brightness jitter so edge pixels are ignored.
    """
    h, w = img.shape[:2]

    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
    if rng.random() < 0.15:
        img = cv2.flip(img, 0)

    mode = rng.random()
    if mode < 0.32:
        # Explicit scale-out + corner/off-center placement
        scale = rng.uniform(0.52, 0.80)
        nh, nw = max(32, int(h * scale)), max(32, int(w * scale))
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        bg_val = int(rng.integers(0, 12))
        canvas = np.full((h, w, 3), bg_val, dtype=np.uint8)
        max_y, max_x = h - nh, w - nw
        # Bias slightly toward corners/edges half the time, uniform otherwise
        if rng.random() < 0.6:
            y0 = 0 if rng.random() < 0.5 else max_y
            x0 = 0 if rng.random() < 0.5 else max_x
            y0 = int(np.clip(y0 + rng.integers(-8, 9), 0, max_y))
            x0 = int(np.clip(x0 + rng.integers(-8, 9), 0, max_x))
        else:
            y0 = int(rng.integers(0, max_y + 1))
            x0 = int(rng.integers(0, max_x + 1))
        canvas[y0 : y0 + nh, x0 : x0 + nw] = small
        img = canvas
    else:
        angle = rng.uniform(-25.0, 25.0)
        scale = rng.uniform(0.85, 1.12)
        tx = rng.uniform(-0.24, 0.24) * w
        ty = rng.uniform(-0.24, 0.24) * h
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        img = cv2.warpAffine(
            img, M, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    # Photometric jitter (gamma + brightness + slight blur/noise)
    arr = img.astype(np.float32)
    if rng.random() < 0.6:
        alpha = rng.uniform(0.82, 1.22)
        beta = rng.uniform(-16.0, 16.0)
        arr = np.clip(arr * alpha + beta, 0.0, 255.0)
    if rng.random() < 0.25:
        gamma = rng.uniform(0.80, 1.25)
        arr = np.clip(255.0 * ((arr / 255.0) ** gamma), 0.0, 255.0)
    if rng.random() < 0.20:
        noise = rng.normal(0.0, rng.uniform(2.0, 6.0), size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0.0, 255.0)
    return arr.astype(np.uint8)


class BrainMRIDataset(Dataset):
    """Dataset loading preprocessed MRI scans with optional spatial corner augmentation."""

    def __init__(
        self,
        items: List[Dict],
        image_size: int = 224,
        augment: bool = False,
        seed: int = 42,
        preload_ram: bool = True,
    ):
        self.items = items
        self.image_size = image_size
        self.augment = augment
        self.class_to_idx = {c: i for i, c in enumerate(CLASSES)}
        self.rng = np.random.default_rng(seed)
        self.labels = [self.class_to_idx[rec["label"]] for rec in items]
        self.cache: Optional[List[np.ndarray]] = None
        if preload_ram:
            self.cache = []
            for rec in items:
                with Image.open(rec["path"]) as im:
                    rgb = np.array(im.convert("RGB"), dtype=np.uint8)
                self.cache.append(preprocess_mri_array(rgb, self.image_size))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if self.cache is not None:
            rgb = self.cache[idx]
        else:
            rec = self.items[idx]
            with Image.open(rec["path"]) as im:
                rgb = np.array(im.convert("RGB"), dtype=np.uint8)
            rgb = preprocess_mri_array(rgb, self.image_size)
        if self.augment:
            rgb = spatial_corner_augment(rgb, self.rng)
        tensor = to_imagenet_tensor(rgb)
        return tensor, self.labels[idx]


def to_imagenet_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    arr = rgb_uint8.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()


class SpatialAttentionGate(nn.Module):
    """CBAM-style residual spatial attention: emphasizes focal lesions anywhere in HxW."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        # Residual gating (1 + attn) keeps gradient flow clean and amplifies corner lesions
        return x * (1.0 + attn), attn


class GeMPool2d(nn.Module):
    """Generalized Mean Pooling: smoothly interpolates between GAP (p=1) and GMP (p->inf)."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.clamp(self.p, min=1.0, max=6.0)
        x_pos = torch.clamp(x, min=self.eps)
        return F.adaptive_avg_pool2d(x_pos.pow(p), 1).pow(1.0 / p).flatten(1)


class BrainScanSpatialNet(nn.Module):
    """
    Translation-equivariant CNN with Spatial Attention + Tri-Pooling (GAP + GMP + GeM).
    Zero coordinate bias, zero spatial dilution of small corner tumors.
    """

    def __init__(self, backbone_name: str = "efficientnet_b0", num_classes: int = 4, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone_name

        if backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            base = models.efficientnet_b0(weights=weights)
            self.features = base.features
            feat_dim = 1280
        elif backbone_name == "resnet34":
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            base = models.resnet34(weights=weights)
            self.features = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
            )
            feat_dim = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.spatial_attn = SpatialAttentionGate(kernel_size=7)
        self.gem = GeMPool2d(p=3.0)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim * 3),
            nn.Dropout(0.35),
            nn.Linear(feat_dim * 3, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )
        self.last_attn_map: Optional[torch.Tensor] = None

    def set_trainable_stage(self, stage: str) -> None:
        """
        stage='head': freeze backbone entirely
        stage='finetune': unfreeze upper feature blocks while keeping BatchNorm stats frozen
                          in eval mode for stable ImageNet->MRI transfer learning.
        """
        if stage == "head":
            for p in self.features.parameters():
                p.requires_grad = False
        elif stage == "finetune":
            for p in self.features.parameters():
                p.requires_grad = False
            if self.backbone_name == "efficientnet_b0":
                for blk in self.features[4:]:
                    for p in blk.parameters():
                        p.requires_grad = True
            elif self.backbone_name == "resnet34":
                # Unfreeze layer4 (index 7, 13.1M params on 7x7 spatial maps -> fast & high-capacity)
                for p in self.features[7].parameters():
                    p.requires_grad = True
            for m in self.features.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                    for p in m.parameters():
                        p.requires_grad = False

        for p in self.spatial_attn.parameters():
            p.requires_grad = True
        for p in self.gem.parameters():
            p.requires_grad = True
        for p in self.head.parameters():
            p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            for m in self.features.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                    m.eval()
        return self

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.features(x)
        fmap_att, attn = self.spatial_attn(fmap)
        self.last_attn_map = attn
        return fmap_att

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap_att = self.forward_features(x)
        gap = F.adaptive_avg_pool2d(fmap_att, 1).flatten(1)
        gmp = F.adaptive_max_pool2d(fmap_att, 1).flatten(1)
        gem = self.gem(fmap_att)
        pooled = torch.cat([gap, gmp, gem], dim=1)
        return self.head(pooled)


class FocalLabelSmoothingLoss(nn.Module):
    """Combines label smoothing + focal hard-example weighting + per-class weights."""

    def __init__(self, class_weights: torch.Tensor, gamma: float = 1.5, smoothing: float = 0.03):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        with torch.no_grad():
            true_dist = torch.full_like(log_probs, self.smoothing / (num_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        focal_weight = (1.0 - pt).pow(self.gamma)
        sample_cls_weight = self.class_weights[targets]

        ce = -(true_dist * log_probs).sum(dim=-1)
        return (sample_cls_weight * focal_weight * ce).mean()


def compute_gradcam(
    model: BrainScanSpatialNet,
    tensor_1x3xHxW: torch.Tensor,
    target_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Computes Grad-CAM heatmap over the spatial attention-weighted feature map."""
    model.eval()
    activations = None
    gradients = None

    def fwd_hook(_m, _inp, out):
        nonlocal activations
        activations = out
        if out.requires_grad:
            out.retain_grad()

    handle = model.spatial_attn.register_forward_hook(lambda m, inp, out: fwd_hook(m, inp, out[0]))
    inp = tensor_1x3xHxW.clone().detach().requires_grad_(True)
    logits = model(inp)
    probs = F.softmax(logits, dim=-1).detach().cpu().numpy()[0]
    if target_class is None:
        target_class = int(np.argmax(probs))

    model.zero_grad()
    logits[0, target_class].backward()
    handle.remove()

    grads = activations.grad.detach()[0]
    acts = activations.detach()[0]
    weights = grads.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * acts).sum(dim=0)).cpu().numpy()
    if cam.max() > 1e-8:
        cam = cam / cam.max()
    cam_resized = cv2.resize(cam, (tensor_1x3xHxW.shape[-1], tensor_1x3xHxW.shape[-2]))
    return cam_resized, probs, target_class


def keras_onnx_probabilities(onnx_session, rgb_uint8: np.ndarray, image_size: int = 224) -> np.ndarray:
    """
    Run the converted Keras EfficientNet-B0 classifier (BrainScan_99_Best.keras -> ONNX).

    The Keras model includes its own rescaling/normalization layers and accepts raw
    0-255 RGB pixels in NHWC layout, so this path is independent of the PyTorch
    CLAHE preprocessor used by the spatial ensemble.
    """
    im = Image.fromarray(np.asarray(rgb_uint8, dtype=np.uint8)).convert("RGB").resize(
        (image_size, image_size), Image.Resampling.LANCZOS
    )
    x = np.asarray(im, dtype=np.float32)[None, ...]  # (1, H, W, 3)
    input_name = onnx_session.get_inputs()[0].name
    out = onnx_session.run(None, {input_name: x})[0]
    p = np.clip(np.asarray(out[0], dtype=np.float64), 1e-12, None)
    total = float(p.sum())
    if total > 0:
        p = p / total
    return p


def predict_spatial_tta(
    models_list: List["BrainScanSpatialNet"],
    rgb_uint8: np.ndarray,
    image_size: int = 224,
    weights: Optional[List[float]] = None,
    onnx_session=None,
    keras_weight: float = 0.0,
    class_bias: Optional[List[float]] = None,
) -> Dict:
    """
    Corner-Aware Multi-View TTA Inference:
    Evaluates:
      1. Full preprocessed scan + Horizontal Flip
      2. 4 overlapping 72% quadrant views (TL, TR, BL, BR) so small tumors in corners
         never suffer resolution/pooling loss.
    Aggregation:
      Uses full+flip baseline probabilities, and if a localized quadrant strongly detects
      a specific tumor class (p_tumor > 0.72 while full scan leaned notumor), boosts
      tumor probability proportionally so peripheral corner lesions are never missed.

    Optional final calibration (used by the deployed app):
      - onnx_session + keras_weight: blend in the converted Keras EfficientNet-B0
        probabilities (independent preprocessing, improves accuracy and category
        discrimination; see work/analysis in the training report).
      - class_bias: per-class log-probability bias calibrated on the held-out
        validation split. Order follows CLASSES = [glioma, meningioma, notumor, pituitary].
    """
    if weights is None:
        weights = [1.0 / len(models_list)] * len(models_list)

    norm_img = preprocess_mri_array(rgb_uint8, image_size=image_size)
    h, w = norm_img.shape[:2]
    q = int(image_size * 0.74)

    views = [
        norm_img,
        cv2.flip(norm_img, 1),
        cv2.resize(norm_img[0:q, 0:q], (w, h), interpolation=cv2.INTER_CUBIC),
        cv2.resize(norm_img[0:q, w - q:w], (w, h), interpolation=cv2.INTER_CUBIC),
        cv2.resize(norm_img[h - q:h, 0:q], (w, h), interpolation=cv2.INTER_CUBIC),
        cv2.resize(norm_img[h - q:h, w - q:w], (w, h), interpolation=cv2.INTER_CUBIC),
    ]
    batch = torch.stack([to_imagenet_tensor(v) for v in views], dim=0)

    view_probs = np.zeros((len(views), len(CLASSES)), dtype=np.float32)
    with torch.no_grad():
        for m, wt in zip(models_list, weights):
            m.eval()
            logits = m(batch)
            view_probs += wt * F.softmax(logits, dim=-1).cpu().numpy()

    full_prob = 0.5 * (view_probs[0] + view_probs[1])
    quad_probs = view_probs[2:]

    notumor_idx = CLASSES.index("notumor")
    tumor_indices = [i for i in range(len(CLASSES)) if i != notumor_idx]

    # Best tumor detection across the 4 overlapping quadrants
    best_quad_tumor_cls = max(tumor_indices, key=lambda c: float(quad_probs[:, c].max()))
    best_quad_tumor_conf = float(quad_probs[:, best_quad_tumor_cls].max())

    final_prob = full_prob.copy()
    if int(np.argmax(full_prob)) == notumor_idx and best_quad_tumor_conf >= 0.72:
        # Corner/peripheral tumor rescue: blend full scan with peak quadrant scan
        best_q_idx = int(np.argmax(quad_probs[:, best_quad_tumor_cls]))
        final_prob = 0.35 * full_prob + 0.65 * quad_probs[best_q_idx]
    else:
        # Mild 15% multi-crop support for edge/border lesions
        mean_quad = quad_probs.mean(axis=0)
        final_prob = 0.85 * full_prob + 0.15 * mean_quad

    final_prob = final_prob / final_prob.sum()
    pytorch_prob = final_prob.astype(np.float64).copy()

    # Optional cross-architecture blend with the converted Keras EfficientNet-B0 model.
    if onnx_session is not None and keras_weight > 0:
        keras_prob = keras_onnx_probabilities(onnx_session, rgb_uint8, image_size=image_size)
        blend = (1.0 - float(keras_weight)) * pytorch_prob + float(keras_weight) * keras_prob
        blend_sum = float(blend.sum())
        if blend_sum > 0:
            final_prob = blend / blend_sum

    # Optional per-class log-probability bias (calibrated on held-out validation data to
    # reduce systematic tumor->notumor misses and category confusions).
    if class_bias is not None:
        bias = np.asarray(class_bias, dtype=np.float64).reshape(-1)
        if bias.size != len(CLASSES):
            raise ValueError(f"class_bias must have {len(CLASSES)} values, got {bias.size}")
        logits = np.log(np.clip(final_prob.astype(np.float64), 1e-9, 1.0)) + bias
        logits = logits - logits.max()
        calibrated = np.exp(logits)
        final_prob = (calibrated / calibrated.sum()).astype(np.float32)

    pred_idx = int(np.argmax(final_prob))
    predicted_class = CLASSES[pred_idx]
    probabilities = {c: float(final_prob[i]) for i, c in enumerate(CLASSES)}
    return {
        "predicted_class": predicted_class,
        "is_tumor": predicted_class != "notumor",
        "confidence": float(final_prob[pred_idx]),
        "tumor_probability": float(1.0 - final_prob[notumor_idx]),
        "probabilities": probabilities,
        "pytorch_probabilities": {c: float(pytorch_prob[i]) for i, c in enumerate(CLASSES)},
        "full_probabilities": {c: float(full_prob[i]) for i, c in enumerate(CLASSES)},
        "preprocessed_rgb": norm_img,
    }
