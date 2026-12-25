
"""Binary gate: brain MRI vs non-brain-MRI. Train this on representative data first."""
from __future__ import annotations
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_gate(pretrained: bool = False) -> nn.Module:
    # The trained checkpoint supplies all weights at inference; no download is needed.
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model

def gate_transform(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

def validate_image_file(uploaded_file, max_pixels: int = 40_000_000):
    """Reject corrupt, unsupported, decompression-bomb and implausibly tiny images."""
    try:
        uploaded_file.seek(0)
        im = Image.open(uploaded_file)
        im.verify()
        uploaded_file.seek(0)
        im = Image.open(uploaded_file).convert("RGB")
        if im.width < 96 or im.height < 96:
            return None, "Image is too small. Upload a clear brain MRI image."
        if im.width * im.height > max_pixels:
            return None, "Image dimensions are too large. Please upload a smaller image."
        return im, None
    except Exception:
        return None, "The file is not a readable image. Upload JPG, PNG, BMP or WEBP."

@torch.inference_mode()
def check_brain_mri(model, pil_image, threshold: float = 0.90, device: str = "cpu", image_size: int = 224):
    """Conservative gate. Returns accepted flag, probability, and explanatory message."""
    model.eval()
    x = gate_transform(image_size)(pil_image).unsqueeze(0).to(device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0]
    # Class index 1 is brain_mri; index 0 is non_brain_mri.
    p_brain = float(probs[1].item())
    accepted = p_brain >= threshold
    msg = "Brain MRI check passed." if accepted else (
        "This image was not confidently recognized as a brain MRI. "
        "Upload a clear axial/coronal/sagittal brain MRI scan."
    )
    return accepted, p_brain, msg
