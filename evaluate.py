import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0

from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
    average_precision_score, precision_recall_curve,
)



#  Model + Checkpoint

def load_model(ckpt_path: str, device: str):
    
    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict):
        class_names = ckpt.get("class_names", None)
        num_classes  = len(class_names) if class_names else 2
    else:
        num_classes  = 2
        class_names  = None

    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features   # 1280

    # ── Matches the simplified head in train.py ──
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5, inplace=True),
        nn.Linear(in_features, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(128, num_classes),
    )

    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state)

    if not class_names:
        class_names = ["Drone", "No Drone"]

    epoch    = ckpt.get("epoch", "?")   if isinstance(ckpt, dict) else "?"
    val_acc  = ckpt.get("val_acc", None) if isinstance(ckpt, dict) else None
    print(f"[INFO] Loaded checkpoint — epoch {epoch}")
    print(f"[INFO] Classes      : {class_names}")
    if val_acc is not None:
        print(f"[INFO] Checkpoint Val Acc : {val_acc:.4f}")

    return model.to(device).eval(), class_names



#  Robust Image Folder

class RobustImageFolder(datasets.ImageFolder):
    def __getitem__(self, index):
        try:
            return super().__getitem__(index)
        except Exception:
            return self.__getitem__((index + 1) % len(self))



#  DataLoader

def get_val_loader(data_dir: str, image_size: int = 224, batch_size: int = 32):
    tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds     = RobustImageFolder(data_dir, transform=tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=False)
    return loader, ds.classes


#  Full Evaluation

@torch.no_grad()
def evaluate(model, loader, device, class_names):
    all_labels, all_preds, all_probs = [], [], []

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()
        preds  = np.argmax(probs, axis=1)
        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )



#  Grad-CAM

class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model       = model
        self.gradients   = None
        self.activations = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image_tensor: torch.Tensor, target_class: int = None):
        self.model.zero_grad()
        logits = self.model(image_tensor)
        if target_class is None:
            target_class = logits.argmax(dim=1).item()

        logits[0, target_class].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, target_class


def visualize_gradcam(model, image_paths: list, transform, class_names: list,
                      device: str, save_dir: str, n_samples: int = 8):
    target_layer = model.features[-1]
    cam_gen = GradCAM(model, target_layer)

    cols = 4
    rows = (min(n_samples, len(image_paths)) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten() if rows * cols > 1 else [axes]

    for i, img_path in enumerate(image_paths[:n_samples]):
        pil_img = Image.open(img_path).convert("RGB")
        tensor  = transform(pil_img).unsqueeze(0).to(device)
        tensor.requires_grad_()

        cam, pred_idx = cam_gen.generate(tensor)
        heatmap = plt.get_cmap("jet")(cam)[:, :, :3]
        overlay = np.array(pil_img.resize((224, 224))) / 255.0
        blended = 0.55 * overlay + 0.45 * heatmap

        axes[i].imshow(blended)
        axes[i].set_title(f"Pred: {class_names[pred_idx]}", fontsize=10, fontweight="bold")
        axes[i].axis("off")

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Grad-CAM Visualizations (EfficientNet-B0)", fontsize=14,
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    out = os.path.join(save_dir, "gradcam.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Grad-CAM saved → {out}")



#  Plot Helpers

def plot_confusion_matrix(cm, class_names, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[0], linewidths=0.5)
    axes[0].set_title("Confusion Matrix (Counts)", fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[1], linewidths=0.5)
    axes[1].set_title("Confusion Matrix (Normalized)", fontweight="bold")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    p = os.path.join(save_dir, "confusion_matrix_eval.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    return p


def plot_roc_pr(labels, probs, save_dir):
    num_classes = probs.shape[1]
    fig, axes   = plt.subplots(1, 2, figsize=(14, 5))

    if num_classes == 2:
        fpr, tpr, _ = roc_curve(labels, probs[:, 1])
        auc = roc_auc_score(labels, probs[:, 1])
        axes[0].plot(fpr, tpr, lw=2, label=f"EfficientNet-B0 (AUC={auc:.4f})")
        axes[0].plot([0, 1], [0, 1], "k--")

        prec, rec, _ = precision_recall_curve(labels, probs[:, 1])
        ap = average_precision_score(labels, probs[:, 1])
        axes[1].plot(rec, prec, lw=2, label=f"AP = {ap:.4f}")
    else:
        colors = plt.cm.tab10(np.linspace(0, 1, num_classes))
        for i in range(num_classes):
            y_bin = (labels == i).astype(int)
            if len(np.unique(y_bin)) > 1:
                fpr, tpr, _ = roc_curve(y_bin, probs[:, i])
                auc = roc_auc_score(y_bin, probs[:, i])
                axes[0].plot(fpr, tpr, lw=2, color=colors[i],
                             label=f"Class {i} (AUC={auc:.4f})")
                prec, rec, _ = precision_recall_curve(y_bin, probs[:, i])
                ap = average_precision_score(y_bin, probs[:, i])
                axes[1].plot(rec, prec, lw=2, color=colors[i],
                             label=f"Class {i} (AP={ap:.4f})")
        axes[0].plot([0, 1], [0, 1], "k--", lw=1)

    for ax, title, xlabel, ylabel in [
        (axes[0], "ROC Curve",             "False Positive Rate", "True Positive Rate"),
        (axes[1], "Precision-Recall Curve", "Recall",             "Precision"),
    ]:
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    p = os.path.join(save_dir, "roc_pr_eval.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    return p


def plot_confidence_distribution(labels, probs, class_names, save_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(probs[labels == 0, 0], bins=30, alpha=0.6,
            label=f"{class_names[0]} Confidence", color="red")
    ax.hist(probs[labels == 1, 1], bins=30, alpha=0.6,
            label=f"{class_names[1]} Confidence", color="green")
    ax.set_title("Prediction Confidence Distribution", fontweight="bold")
    ax.set_xlabel("Confidence Score")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p = os.path.join(save_dir, "confidence_distribution.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    return p




def main():
    parser = argparse.ArgumentParser(description="Drone Detection — Evaluation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir",   required=True, help="Validation/test folder")
    parser.add_argument("--output_dir", default="./outputs/eval")
    parser.add_argument("--device",     default="auto")
    parser.add_argument("--gradcam",    action="store_true")
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") \
             if args.device == "auto" else args.device
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    model, class_names = load_model(args.checkpoint, device)
    loader, detected   = get_val_loader(args.data_dir)
    if detected:
        class_names = detected

    labels, preds, probs = evaluate(model, loader, device, class_names)

    print("\n" + "=" * 60)
    print("  EVALUATION REPORT")
    print("=" * 60)
    print(classification_report(labels, preds, target_names=class_names, digits=4))

    cm          = confusion_matrix(labels, preds)
    num_classes = len(class_names)
    if num_classes == 2:
        auc = roc_auc_score(labels, probs[:, 1])
        ap  = average_precision_score(labels, probs[:, 1])
    else:
        auc = roc_auc_score(labels, probs, multi_class="ovr", average="weighted")
        ap_scores = []
        for i in range(num_classes):
            y_bin = (labels == i).astype(int)
            if len(np.unique(y_bin)) > 1:
                ap_scores.append(average_precision_score(y_bin, probs[:, i]))
        ap = float(np.mean(ap_scores)) if ap_scores else 0.0

    acc = (labels == preds).mean()
    print(f"  Overall Accuracy  : {acc:.4f}")
    print(f"  ROC-AUC           : {auc:.4f}")
    print(f"  Average Precision : {ap:.4f}")
    print("=" * 60)

    plot_confusion_matrix(cm, class_names, args.output_dir)
    plot_roc_pr(labels, probs, args.output_dir)
    plot_confidence_distribution(labels, probs, class_names, args.output_dir)

    if args.gradcam:
        sample_paths = []
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for img_path in sorted(Path(args.data_dir).rglob("*")):
            if img_path.suffix.lower() in exts and len(sample_paths) < 16:
                sample_paths.append(str(img_path))

        if sample_paths:
            tf = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            visualize_gradcam(model, sample_paths, tf, class_names, device, args.output_dir)
        else:
            print("[WARN] No images found for Grad-CAM visualization")

    print(f"\n[INFO] All plots saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
