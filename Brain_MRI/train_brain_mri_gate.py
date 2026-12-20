
"""Train the brain-MRI input gate.

Expected directory:
dataset/
  train/
    non_brain_mri/  # knee/spine/chest MRI, CT, X-ray, photos, illustrations, objects
    brain_mri/      # valid brain MRI images from varied sources/sequences
  val/
    non_brain_mri/
    brain_mri/
  test/
    non_brain_mri/
    brain_mri/

Keep patient-level separation between train/val/test. Do not put slices from the
same patient in multiple splits. Include hard negatives that resemble brain scans.
"""
from pathlib import Path
import argparse, json, copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim import AdamW

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--output", default="Brain_MRI/brain_mri_gate.pt")
    ap.add_argument("--threshold", type=float, default=0.90)
    args = ap.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean, std = (0.485,0.456,0.406), (0.229,0.224,0.225)
    train_tf = transforms.Compose([
        transforms.Resize((256,256)),
        transforms.RandomResizedCrop(224, scale=(0.78,1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.18, contrast=0.18),
        transforms.ToTensor(), transforms.Normalize(mean,std)
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224,224)), transforms.ToTensor(),
        transforms.Normalize(mean,std)
    ])
    base = Path(args.data)
    train_ds = datasets.ImageFolder(base/"train", transform=train_tf)
    val_ds = datasets.ImageFolder(base/"val", transform=eval_tf)
    test_ds = datasets.ImageFolder(base/"test", transform=eval_tf)
    expected = ["non_brain_mri", "brain_mri"]
    if train_ds.classes != expected:
        raise ValueError(f"Folder order must be {expected}; found {train_ds.classes}")
    if val_ds.classes != expected or test_ds.classes != expected:
        raise ValueError("train/val/test must contain the same two class folders.")
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)
    opt = AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state = float("inf"), None

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for xb,yb in train_dl:
            xb,yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb),yb)
            loss.backward()
            opt.step()
            total += loss.item()*len(yb)
        model.eval()
        val_loss, n = 0.0, 0
        with torch.inference_mode():
            for xb,yb in val_dl:
                xb,yb=xb.to(device),yb.to(device)
                val_loss += loss_fn(model(xb),yb).item()*len(yb); n += len(yb)
        val_loss /= max(n,1)
        print(f"Epoch {epoch+1}/{args.epochs} train_loss={total/len(train_ds):.4f} val_loss={val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    y_true, y_pred, p_brain = [], [], []
    with torch.inference_mode():
        for xb,yb in test_dl:
            probs = torch.softmax(model(xb.to(device)),dim=1).cpu()
            y_true.extend(yb.tolist()); y_pred.extend(probs.argmax(1).tolist())
            p_brain.extend(probs[:,1].tolist())
    print("Test report (0=non_brain_mri, 1=brain_mri):")
    print(classification_report(y_true,y_pred,target_names=expected,digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(y_true,y_pred))
    # Save weights only. Choose final threshold using validation/test operating-point analysis,
    # prioritizing low false-accept rate on the negative class.
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),out)
    config = {
        "classes": expected, "image_size": 224,
        "brain_mri_accept_threshold": args.threshold,
        "checkpoint": out.name,
        "note": "Threshold is a starting value. Calibrate on a separate representative validation set."
    }
    (out.parent/"brain_mri_gate_config.json").write_text(json.dumps(config,indent=2))
    print(f"Saved {out}. Review false-accept rate before deployment.")

if __name__ == "__main__":
    main()
