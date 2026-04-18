import os
import shutil
import argparse
import random
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image



#  Dataset Structure Inspector

def inspect_dataset(root_dir: str) -> dict:
    
    info = {}
    root = Path(root_dir)
    print(f"\n[INFO] Inspecting dataset at: {root.resolve()}")

    for split in ["train", "val", "test"]:
        split_path = root / split
        if not split_path.exists():
            continue
        classes = [d.name for d in split_path.iterdir() if d.is_dir()]
        info[split] = {}
        for cls in sorted(classes):
            exts  = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            imgs  = [f for f in (split_path / cls).iterdir() if f.suffix.lower() in exts]
            info[split][cls] = len(imgs)

    for split, classes in info.items():
        total = sum(classes.values())
        print(f"\n  [{split.upper()}]  — {total} total images")
        for cls, cnt in classes.items():
            pct = cnt / total * 100 if total else 0
            print(f"    {cls:<20} {cnt:>6} images  ({pct:.1f}%)")

    return info



#  Class Distribution Bar Chart

def plot_class_distribution(info: dict, save_dir: str):
    splits = list(info.keys())
    n_splits = len(splits)
    fig, axes = plt.subplots(1, n_splits, figsize=(5 * n_splits, 5))
    if n_splits == 1:
        axes = [axes]

    colors = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12"]
    for ax, split in zip(axes, splits):
        classes = list(info[split].keys())
        counts  = list(info[split].values())
        bars = ax.bar(classes, counts, color=colors[:len(classes)], edgecolor="white", linewidth=1.2)
        ax.set_title(f"{split.capitalize()} Set", fontsize=13, fontweight="bold")
        ax.set_ylabel("Number of Images")
        ax.set_xlabel("Class")
        for bar, cnt in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                    str(cnt), ha="center", va="bottom", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    plt.suptitle("Class Distribution — Drone Detection Dataset",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(save_dir, "class_distribution.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Class distribution saved → {out}")



#  Image Sample Grid

def plot_sample_grid(root_dir: str, save_dir: str, n_per_class: int = 8):
    root = Path(root_dir)
    train_dir = root / "train"
    if not train_dir.exists():
        print("[WARN] train/ directory not found, skipping sample grid.")
        return

    classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    exts    = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    rows    = len(classes)
    fig, axes = plt.subplots(rows, n_per_class, figsize=(n_per_class * 2, rows * 2.5))

    if rows == 1:
        axes = [axes]

    for r, cls in enumerate(classes):
        cls_dir = train_dir / cls
        imgs    = [f for f in cls_dir.iterdir() if f.suffix.lower() in exts]
        samples = random.sample(imgs, min(n_per_class, len(imgs)))
        for c in range(n_per_class):
            ax = axes[r][c]
            if c < len(samples):
                img = Image.open(samples[c]).convert("RGB").resize((128, 128))
                ax.imshow(img)
            ax.axis("off")
            if c == 0:
                ax.set_title(cls, fontsize=11, fontweight="bold", loc="left", pad=4)

    plt.suptitle("Sample Images per Class", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = os.path.join(save_dir, "sample_grid.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Sample grid saved → {out}")



#  Image Statistics

def compute_dataset_stats(root_dir: str, n_samples: int = 500):
    
    root = Path(root_dir) / "train"
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_imgs = list(root.rglob("*"))
    all_imgs = [f for f in all_imgs if f.suffix.lower() in exts]

    sample  = random.sample(all_imgs, min(n_samples, len(all_imgs)))
    pixels  = []
    sizes   = []

    for p in sample:
        try:
            img = np.array(Image.open(p).convert("RGB").resize((224, 224))).astype(np.float32) / 255.0
            pixels.append(img.reshape(-1, 3))
            sizes.append(Image.open(p).size)
        except Exception:
            pass

    if not pixels:
        print("[WARN] No images found for stats computation.")
        return

    all_pixels = np.concatenate(pixels, axis=0)
    mean = all_pixels.mean(axis=0)
    std  = all_pixels.std(axis=0)
    widths, heights = zip(*sizes)

    print("\n[INFO] Dataset Statistics (sampled from train):")
    print(f"  Samples analysed : {len(pixels)}")
    print(f"  Mean (R,G,B)     : {mean.round(4).tolist()}")
    print(f"  Std  (R,G,B)     : {std.round(4).tolist()}")
    print(f"  Avg width        : {np.mean(widths):.0f}px")
    print(f"  Avg height       : {np.mean(heights):.0f}px")
    print(f"  Min size         : {min(widths)}x{min(heights)}")
    print(f"  Max size         : {max(widths)}x{max(heights)}")

    return {"mean": mean.tolist(), "std": std.tolist()}



#  Image Validation & Corruption Detection

def validate_and_clean_images(root_dir: str):
    
    root = Path(root_dir)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    corrupted = []
    valid = 0
    
    print(f"\n[INFO] Validating images in: {root.resolve()}")
    
    for img_path in root.rglob("*"):
        if img_path.suffix.lower() not in exts:
            continue
        
        try:
            # Try to open and load the image data
            with Image.open(img_path) as img:
                img.load()  # Force load to catch JPEG corruption
            valid += 1
        except Exception as e:
            print(f"  [CORRUPT] {img_path.relative_to(root)}")
            corrupted.append(img_path)
    
    # Remove corrupted files
    for img_path in corrupted:
        try:
            img_path.unlink()
            print(f"    → Removed {img_path.name}")
        except Exception as e:
            print(f"    [ERROR] Could not delete {img_path.name}: {e}")
    
    print(f"\n[INFO] Validation complete:")
    print(f"  Valid images   : {valid}")
    print(f"  Corrupted files: {len(corrupted)} (removed)")
    
    return len(corrupted)



#  Auto-Split (if only one flat folder exists)

def auto_split_dataset(src_dir: str, dest_dir: str, val_ratio: float = 0.15, seed: int = 42):
   
    random.seed(seed)
    src = Path(src_dir)
    dst = Path(dest_dir)
    classes = [d.name for d in src.iterdir() if d.is_dir()]

    if not classes:
        print("[ERROR] No class subdirectories found in source.")
        return

    print(f"\n[INFO] Auto-splitting dataset | val ratio: {val_ratio}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for cls in classes:
        imgs = list((src / cls).glob("*"))
        imgs = [f for f in imgs if f.suffix.lower() in exts]
        random.shuffle(imgs)

        n_val   = int(len(imgs) * val_ratio)
        val_imgs = imgs[:n_val]
        train_imgs = imgs[n_val:]

        for split, split_imgs in [("train", train_imgs), ("val", val_imgs)]:
            out = dst / split / cls
            out.mkdir(parents=True, exist_ok=True)
            for img in split_imgs:
                shutil.copy2(img, out / img.name)

        print(f"  {cls:<20}  train: {len(train_imgs)}  val: {len(val_imgs)}")

    print(f"[INFO] Split dataset saved to: {dst.resolve()}")



#  CLI

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Drone Detection — Data Prep & EDA")
    parser.add_argument("--data_dir",   required=True, help="Root dataset directory")
    parser.add_argument("--output_dir", default="./outputs/eda")
    parser.add_argument("--split",      action="store_true", help="Auto-split into train/val")
    parser.add_argument("--split_dest", default="./data_split")
    parser.add_argument("--val_ratio",  type=float, default=0.15)
    parser.add_argument("--validate",   action="store_true", help="Validate and remove corrupted images")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Validate and clean images first if requested
    if args.validate:
        validate_and_clean_images(args.data_dir)

    if args.split:
        auto_split_dataset(args.data_dir, args.split_dest, args.val_ratio)
        args.data_dir = args.split_dest

    info = inspect_dataset(args.data_dir)
    if info:
        plot_class_distribution(info, args.output_dir)
        plot_sample_grid(args.data_dir, args.output_dir)
        compute_dataset_stats(args.data_dir)
    else:
        print("[WARN] No train/val/test structure found. Use --split to create one.")
