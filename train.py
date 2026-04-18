import os
import time
import copy
import hashlib
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)

import logging
from pathlib import Path



#  Logger Setup

def setup_logger(log_dir: str) -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("DroneDetection")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(os.path.join(log_dir, "training.log"))
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger




class Config:
    DATA_DIR        = "./data"
    CHECKPOINT_DIR  = "./checkpoints"
    LOG_DIR         = "./logs"
    OUTPUT_DIR      = "./outputs"

    
    NUM_CLASSES     = 2
    PRETRAINED      = True
    FREEZE_BACKBONE = True
    EPOCHS          = 30
    BATCH_SIZE      = 32
    NUM_WORKERS     = 4
    IMAGE_SIZE      = 224
    LEARNING_RATE   = 1e-3     
    WEIGHT_DECAY    = 1e-3
    LABEL_SMOOTHING = 0.1
    SCHEDULER       = "cosine"
    EARLY_STOPPING  = 5
    SEED            = 42
    DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
    CLASS_NAMES     = ["Drone", "No Drone"]



#  Reproducibility

def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



#  Data Leakage Check

def check_data_leakage(train_dir: str, val_dir: str, logger: logging.Logger):
    
    logger.info("─" * 60)
    logger.info("Data Leakage Check")
    logger.info("─" * 60)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    train_files = {
        p.name: p
        for p in Path(train_dir).rglob("*")
        if p.suffix.lower() in exts
    }
    val_files = {
        p.name: p
        for p in Path(val_dir).rglob("*")
        if p.suffix.lower() in exts
    }

    # 1.Filename overlap
    common_names = set(train_files.keys()) & set(val_files.keys())
    if common_names:
        logger.warning(
            f"[LEAKAGE] {len(common_names)} filenames appear in BOTH train and val! "
            f"First offenders: {list(common_names)[:5]}"
        )
    else:
        logger.info("  Filename check : PASS — no shared filenames")

    # 2.Hash-based duplicate detection
    def quick_hash(path: Path) -> str:
        h = hashlib.md5()
        with open(path, "rb") as f:
            h.update(f.read(65536))   
        return h.hexdigest()

    MAX_HASH = 2000
    train_sample = list(train_files.values())[:MAX_HASH]
    val_sample   = list(val_files.values())[:MAX_HASH]

    train_hashes = {quick_hash(p) for p in train_sample}
    val_hashes   = {quick_hash(p) for p in val_sample}

    hash_overlap = train_hashes & val_hashes
    if hash_overlap:
        logger.warning(
            f"[LEAKAGE] {len(hash_overlap)} files have IDENTICAL content in "
            f"train and val (possible renamed duplicates)!"
        )
    else:
        logger.info("  Hash check     : PASS — no duplicate file content found")

    logger.info("─" * 60)



#  Data Transforms  (AGGRESSIVE AUGMENTATION)

def get_transforms(image_size: int = 224):
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Resize((image_size + 48, image_size + 48)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=30),          
        transforms.RandomPerspective(distortion_scale=0.4, p=0.4),  

      
        transforms.ColorJitter(
            brightness=0.5, contrast=0.5,               
            saturation=0.4, hue=0.15
        ),
        transforms.RandomGrayscale(p=0.10),             
        transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)), 

       
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),

        
        transforms.RandomErasing(p=0.4, scale=(0.02, 0.20), ratio=(0.3, 3.0)), 
    ])

    val_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])

    return train_tf, val_tf



#  Robust Image Folder

class RobustImageFolder(datasets.ImageFolder):
    def __getitem__(self, index):
        try:
            return super().__getitem__(index)
        except Exception:
            return self.__getitem__((index + 1) % len(self))



#  Dataset Loader

def load_datasets(cfg: Config, logger: logging.Logger):
    train_tf, val_tf = get_transforms(cfg.IMAGE_SIZE)

    train_dir = os.path.join(cfg.DATA_DIR, "train")
    val_dir   = os.path.join(cfg.DATA_DIR, "val")

    if not os.path.exists(val_dir):
        val_dir = os.path.join(cfg.DATA_DIR, "test")
        logger.warning(f"'val/' not found — using '{val_dir}' as validation set.")


    check_data_leakage(train_dir, val_dir, logger)

    train_ds = RobustImageFolder(train_dir, transform=train_tf)
    val_ds   = RobustImageFolder(val_dir,   transform=val_tf)

    cfg.CLASS_NAMES = train_ds.classes
    cfg.NUM_CLASSES = len(train_ds.classes)
    logger.info(f"Classes detected : {cfg.CLASS_NAMES}")
    logger.info(f"Train samples    : {len(train_ds)}")
    logger.info(f"Val   samples    : {len(val_ds)}")

    class_counts  = np.bincount([s[1] for s in train_ds.samples])
    class_weights = torch.FloatTensor(1.0 / class_counts)
    class_weights = class_weights / class_weights.sum()
    logger.info(f"Class counts     : {dict(zip(cfg.CLASS_NAMES, class_counts.tolist()))}")
    logger.info(f"Class weights    : {dict(zip(cfg.CLASS_NAMES, class_weights.tolist()))}")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=True
    )
    return train_loader, val_loader, class_weights



#  EfficientNet-B0

def build_model(cfg: Config) -> nn.Module:
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if cfg.PRETRAINED else None
    model   = efficientnet_b0(weights=weights)

    for param in model.features.parameters():
        param.requires_grad = False

    
    in_features = model.classifier[1].in_features 
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5, inplace=True),   
        nn.Linear(in_features, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),   
        nn.Linear(128, cfg.NUM_CLASSES),
    )

    return model



#  Training Loop

def train_one_epoch(model, loader, criterion, optimizer, device, cfg):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total   += labels.size(0)

    return running_loss / total, correct / total



#  Validation Loop

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels, all_probs = [], [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss    = criterion(outputs, labels)

        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)

        running_loss += loss.item() * images.size(0)
        correct += predicted.eq(labels).sum().item()
        total   += labels.size(0)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    return (
        running_loss / total,
        correct / total,
        np.array(all_preds),
        np.array(all_labels),
        np.array(all_probs),
    )



#  Plotting Utilities

def plot_training_curves(history: dict, save_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=4)
    axes[0].plot(epochs, history["val_loss"],   "r-o", label="Val Loss",   markersize=4)
    axes[0].set_title("Loss Curve", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], "b-o", label="Train Acc", markersize=4)
    axes[1].plot(epochs, history["val_acc"],   "r-o", label="Val Acc",   markersize=4)
    axes[1].set_title("Accuracy Curve", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_confusion_matrix(cm, class_names: list, save_dir: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
        linewidths=0.5, linecolor="gray"
    )
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    plt.tight_layout()
    path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_roc_curve(labels, probs, class_names, save_dir):
    fig, ax = plt.subplots(figsize=(7, 6))
    if probs.shape[1] == 2:
        fpr, tpr, _ = roc_curve(labels, probs[:, 1])
        auc = roc_auc_score(labels, probs[:, 1])
        ax.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC Curve", fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, "roc_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path



#  Main Training Pipeline

def main(cfg: Config):
    set_seed(cfg.SEED)
    Path(cfg.CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    Path(cfg.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    logger = setup_logger(cfg.LOG_DIR)

    device = torch.device(cfg.DEVICE)
    logger.info(f"Using device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")


    train_loader, val_loader, class_weights = load_datasets(cfg, logger)

    
    model = build_model(cfg).to(device)
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total params     : {total_params:,}")
    logger.info(f"Trainable params : {trainable_params:,}  "
                f"({100 * trainable_params / total_params:.1f}% of total)")


    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=cfg.LABEL_SMOOTHING,    # ── CHANGE ──
    )


    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.LEARNING_RATE,
        weight_decay=cfg.WEIGHT_DECAY,           # ── CHANGE: 1e-3 ──
    )


    if cfg.SCHEDULER == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=1e-6)
    else:
        scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)

    
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc   = 0.0
    best_val_loss  = float("inf")
    best_model_wts = copy.deepcopy(model.state_dict())
    early_stop_cnt = 0

    logger.info("=" * 60)
    logger.info("Starting Training  (backbone frozen — head only)")
    logger.info("=" * 60)

    for epoch in range(1, cfg.EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, cfg
        )
        val_loss, val_acc, val_preds, val_labels, val_probs = validate(
            model, val_loader, criterion, device
        )

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]

        logger.info(
            f"Epoch [{epoch:03d}/{cfg.EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
            f"LR: {lr_now:.2e} | {elapsed:.1f}s"
        )

    
        if val_acc > best_val_acc:
            best_val_acc   = val_acc
            best_val_loss  = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, "best_model.pth")
            torch.save({
                "epoch"       : epoch,
                "model_state" : best_model_wts,
                "optimizer"   : optimizer.state_dict(),
                "val_acc"     : best_val_acc,
                "val_loss"    : best_val_loss,
                "class_names" : cfg.CLASS_NAMES,
                "config"      : vars(cfg),
            }, ckpt_path)
            logger.info(f"  ✔ Best model saved  →  Val Acc: {best_val_acc:.4f}")
            early_stop_cnt = 0
        else:
            if val_loss >= best_val_loss:
                early_stop_cnt += 1
                logger.info(
                    f"  Early-stop counter: {early_stop_cnt}/{cfg.EARLY_STOPPING}"
                )
            else:
                best_val_loss  = val_loss
                early_stop_cnt = 0

            if early_stop_cnt >= cfg.EARLY_STOPPING:
                logger.info(f"Early stopping triggered at epoch {epoch}.")
                break

  
    model.load_state_dict(best_model_wts)

    logger.info("=" * 60)
    logger.info("Final Evaluation on Validation Set")
    logger.info("=" * 60)
    _, final_acc, final_preds, final_labels, final_probs = validate(
        model, val_loader, criterion, device
    )

    report = classification_report(
        final_labels, final_preds, target_names=cfg.CLASS_NAMES, digits=4
    )
    logger.info(f"\n{report}")

    cm = confusion_matrix(final_labels, final_preds)
    if final_probs.shape[1] == 2:
        roc_auc = roc_auc_score(final_labels, final_probs[:, 1])
        ap      = average_precision_score(final_labels, final_probs[:, 1])
        logger.info(f"ROC-AUC : {roc_auc:.4f}")
        logger.info(f"Avg Precision (AP): {ap:.4f}")


    plot_training_curves(history, cfg.OUTPUT_DIR)
    plot_confusion_matrix(cm, cfg.CLASS_NAMES, cfg.OUTPUT_DIR)
    plot_roc_curve(final_labels, final_probs, cfg.CLASS_NAMES, cfg.OUTPUT_DIR)
    logger.info(f"Plots saved to: {cfg.OUTPUT_DIR}/")

    pd.DataFrame(history).to_csv(
        os.path.join(cfg.OUTPUT_DIR, "training_history.csv"), index=False
    )
    torch.save(model.state_dict(), os.path.join(cfg.CHECKPOINT_DIR, "last_model.pth"))

    logger.info(f"\nBest Val Accuracy : {best_val_acc:.4f}")
    logger.info("Training complete.")



#  CLI Entry Point

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Drone Detection — EfficientNet-B0 Training")
    parser.add_argument("--data_dir",       type=str,   default="./data")
    parser.add_argument("--epochs",         type=int,   default=30)
    parser.add_argument("--batch_size",     type=int,   default=32)
    parser.add_argument("--lr",             type=float, default=1e-3)
    parser.add_argument("--weight_decay",   type=float, default=1e-3)
    parser.add_argument("--label_smoothing",type=float, default=0.1)
    parser.add_argument("--scheduler",      type=str,   default="cosine",
                        choices=["cosine", "plateau"])
    parser.add_argument("--output_dir",     type=str,   default="./outputs")
    parser.add_argument("--checkpoint_dir", type=str,   default="./checkpoints")
    
    parser.add_argument("--no_freeze",      action="store_true",
                        help="Unfreeze backbone for full fine-tuning (not recommended)")
    args = parser.parse_args()

    cfg = Config()
    cfg.DATA_DIR        = args.data_dir
    cfg.EPOCHS          = args.epochs
    cfg.BATCH_SIZE      = args.batch_size
    cfg.LEARNING_RATE   = args.lr
    cfg.WEIGHT_DECAY    = args.weight_decay
    cfg.LABEL_SMOOTHING = args.label_smoothing
    cfg.SCHEDULER       = args.scheduler
    cfg.OUTPUT_DIR      = args.output_dir
    cfg.CHECKPOINT_DIR  = args.checkpoint_dir
    cfg.FREEZE_BACKBONE = not args.no_freeze 

    main(cfg)
