import os
import sys
import argparse
import time
import cv2
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


#  Model Loader

def load_model(checkpoint_path: str, num_classes: int = None, device: str = "cpu") -> nn.Module:
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Infer num_classes from checkpoint if not provided
    if num_classes is None:
        if isinstance(checkpoint, dict):
            class_names = checkpoint.get("class_names", None)
            num_classes = len(class_names) if class_names else 3
        else:
            num_classes = 3
    
    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5, inplace=True),
        nn.Linear(in_features, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(128, num_classes),
    )

    if "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
        class_names = checkpoint.get("class_names", ["Aeroplanes", "Birds", "Drones"])
        print(f"[INFO] Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")
        print(f"[INFO] Classes: {class_names}")
        val_acc = checkpoint.get('val_acc', None)
        if val_acc is not None:
            print(f"[INFO] Checkpoint Val Acc: {val_acc:.4f}")
    else:
        model.load_state_dict(checkpoint)
        class_names = ["Aeroplanes", "Birds", "Drones"]

    model = model.to(device)
    model.eval()
    return model, class_names



#  Transforms

def get_inference_transform(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])



#  Single Image Prediction

@torch.no_grad()
def predict_image(model, image_path: str, transform, class_names: list, device: str):
    
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"\n[WARN] Skipping corrupted image: {image_path}")
        return None
    
    tensor = transform(img).unsqueeze(0).to(device)

    t0 = time.time()
    logits = model(tensor)
    latency_ms = (time.time() - t0) * 1000

    probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
    pred_idx = np.argmax(probs)
    pred_class = class_names[pred_idx]
    confidence = probs[pred_idx]

    return {
        "image"      : image_path,
        "prediction" : pred_class,
        "confidence" : float(confidence),
        "probabilities": {cls: float(p) for cls, p in zip(class_names, probs)},
        "latency_ms" : round(latency_ms, 2),
    }



#  Batch Prediction on Directory

def predict_directory(model, folder: str, transform, class_names: list, device: str):
    
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    image_paths = [p for p in Path(folder).rglob("*") if p.suffix.lower() in exts]

    if not image_paths:
        print(f"[WARN] No images found in {folder}")
        return []

    results = []
    skipped = 0
    for idx, path in enumerate(image_paths):
        result = predict_image(model, str(path), transform, class_names, device)
        if result is not None:
            results.append(result)
            bar = "█" * ((len(results) * 30 // len(image_paths)))
            print(f"\r[{bar:<30}] {len(results)}/{len(image_paths)}  {result['prediction']} ({result['confidence']:.2%})", end="")
        else:
            skipped += 1

    if skipped > 0:
        print(f"\n[INFO] Skipped {skipped} corrupted images")
    else:
        print()
    return results



#  Webcam / Video Stream Inference

def predict_stream(model, transform, class_names: list, device: str,
                   source=0, conf_threshold: float = 0.6):
    
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        return

    print("[INFO] Press 'q' to quit.")
    font        = cv2.FONT_HERSHEY_SIMPLEX
    drone_color = (0, 0, 255)    # Red
    safe_color  = (0, 200, 0)    # Green

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        tensor = transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        pred_idx   = np.argmax(probs)
        pred_class = class_names[pred_idx]
        confidence = probs[pred_idx]
        color      = drone_color if pred_idx == 0 else safe_color

        # Overlay on frame
        label = f"{pred_class}: {confidence:.1%}"
        cv2.rectangle(frame, (5, 5), (300, 50), (0, 0, 0), -1)
        cv2.putText(frame, label, (10, 38), font, 1.0, color, 2, cv2.LINE_AA)

        # Probability bars
        for i, (cls, prob) in enumerate(zip(class_names, probs)):
            bar_w = int(prob * 200)
            y     = 60 + i * 30
            cv2.rectangle(frame, (5, y), (5 + bar_w, y + 20), color, -1)
            cv2.putText(frame, f"{cls}: {prob:.2%}", (10, y + 15), font, 0.5, (255, 255, 255), 1)

        cv2.imshow("Drone Detection — EfficientNet-B0", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()



#  Report Printer

def print_results(results: list):
    total   = len(results)
    drones  = sum(1 for r in results if r["prediction"] == "Drone")
    no_drone = total - drones
    avg_conf = np.mean([r["confidence"] for r in results])

    print("\n" + "=" * 60)
    print("  DRONE DETECTION — BATCH RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Total images processed : {total}")
    print(f"  Drone detected         : {drones}  ({drones/total:.1%})")
    print(f"  No Drone               : {no_drone} ({no_drone/total:.1%})")
    print(f"  Average confidence     : {avg_conf:.4f}")
    print("=" * 60)
    print(f"\n{'Image':<50} {'Prediction':<12} {'Confidence':>12}")
    print("-" * 75)
    for r in results:
        name = Path(r["image"]).name[:48]
        print(f"  {name:<48} {r['prediction']:<12} {r['confidence']:>10.2%}")
    print("=" * 60)



#  CLI Entry Point

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Drone Detection — Inference")
    parser.add_argument("--checkpoint",  required=True,  help="Path to best_model.pth")
    parser.add_argument("--input",       default=None,   help="Image file or directory")
    parser.add_argument("--webcam",      action="store_true", help="Run on webcam")
    parser.add_argument("--video",       default=None,   help="Run on video file")
    parser.add_argument("--device",      default="auto")
    parser.add_argument("--image_size",  type=int, default=224)
    parser.add_argument("--save_csv",    default=None,   help="Save results to CSV")
    args = parser.parse_args()

    device = (
        "cuda" if torch.cuda.is_available()
        else "cpu"
    ) if args.device == "auto" else args.device

    print(f"[INFO] Using device: {device}")
    model, class_names = load_model(args.checkpoint, device=device)
    transform = get_inference_transform(args.image_size)

    if args.webcam:
        predict_stream(model, transform, class_names, device, source=0)

    elif args.video:
        predict_stream(model, transform, class_names, device, source=args.video)

    elif args.input:
        path = Path(args.input)
        if path.is_file():
            result = predict_image(model, str(path), transform, class_names, device)
            print(f"\n  Image      : {result['image']}")
            print(f"  Prediction : {result['prediction']}")
            print(f"  Confidence : {result['confidence']:.4f}")
            print(f"  Probabilities: {result['probabilities']}")
            print(f"  Latency    : {result['latency_ms']} ms")
        elif path.is_dir():
            results = predict_directory(model, str(path), transform, class_names, device)
            print_results(results)
            if args.save_csv:
                import pandas as pd
                pd.DataFrame(results).to_csv(args.save_csv, index=False)
                print(f"\n[INFO] Results saved to: {args.save_csv}")
        else:
            print(f"[ERROR] Invalid input path: {args.input}")
    else:
        print("[INFO] No input specified. Use --input, --webcam, or --video")
        parser.print_help()
