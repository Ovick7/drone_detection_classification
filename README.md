# Drone Detection: Multi-class Image Classification

Production-grade deep learning pipeline for real-time drone detection using EfficientNet-B0 with transfer learning from ImageNet pretrained weights. Implements frozen backbone feature extraction, aggressive regularization techniques, and comprehensive evaluation metrics to achieve reliable classification performance on unseen data.

## Project Overview

| Property | Value |
|----------|-------|
| Task | Multi-class Image Classification |
| Classes | Aeroplanes, Birds, Drones |
| Model | EfficientNet-B0 (ImageNet pretrained, backbone frozen) |
| Framework | PyTorch 2.1+ |
| Input Resolution | 224 x 224 x 3 |
| Dataset | [Kaggle Drone Detection Dataset](https://www.kaggle.com/datasets/maryamlsgumel/drone-detection-dataset) |

## Table of Contents

- [Project Overview](#project-overview)
- [Regularization Techniques](#regularization-techniques)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Architecture](#architecture)
- [Setup and Installation](#setup-and-installation)
- [Usage](#usage)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference](#inference)

## Regularization Techniques

### Frozen Backbone Architecture

The EfficientNet-B0 feature extractor remains frozen during training. Only the small classifier head is optimized. This architecture reduces trainable parameters from 4.3M to 164K (96% reduction), preventing the model from memorizing training data.

### Simplified Classifier Head

```
Dropout(0.5) -> Linear(1280 -> 128) -> ReLU -> Dropout(0.3) -> Linear(128 -> 3)
```

Reduced hidden layer dimension and increased dropout rates at both stages significantly constrain model capacity.

### Label Smoothing

Label smoothing value of 0.1 is applied directly to CrossEntropyLoss. This prevents the model from pushing logits toward extreme values and eliminates overconfident predictions.

### Enhanced Weight Decay

L2 regularization weight decay increased to 1e-3, providing 10x stronger regularization on classifier head parameters.

### Aggressive Data Augmentation

Training augmentations include:
- Random rotation up to 30 degrees
- Random perspective transformation (distortion scale 0.4, probability 0.4)
- Gaussian blur (kernel size 5, sigma range 0.1-2.0)
- Color jitter (brightness 0.5, contrast 0.5, saturation 0.4, hue 0.15)
- Random grayscale conversion (probability 0.1)
- Random erasing/occlusion (probability 0.4, scale 0.02-0.20)

### Early Stopping with Data Leakage Detection

Early stopping patience set to 5 epochs, monitoring validation loss for improved sensitivity to divergence. Automatic data leakage detection runs before training via:
- Filename overlap detection across train/val splits
- MD5 hash comparison to identify duplicate files

## Dataset

### Source

[Kaggle Drone Detection Dataset](https://www.kaggle.com/datasets/maryamlsgumel/drone-detection-dataset)

### Download Instructions

```bash
pip install kaggle
# Place API token at ~/.kaggle/kaggle.json
kaggle datasets download -d maryamlsgumel/drone-detection-dataset --unzip -p ./data
```

### Directory Structure

```
BirdVsDroneVsAirplane/
├── Aeroplanes/
│   ├── plane_001.jpg
│   └── ...
├── Birds/
│   ├── bird_001.jpg
│   └── ...
└── Drones/
    ├── drone_001.jpg
    └── ...
```

To auto-split the dataset:
```bash
python data_prep.py --data_dir BirdVsDroneVsAirplane --split --split_dest data_split --val_ratio 0.15
```

## Project Structure

```
drone_detection/
├── data_prep.py                 # Dataset inspection, EDA, auto-split
├── train.py                     # Training pipeline with regularization
├── evaluate.py                  # Comprehensive evaluation and Grad-CAM
├── predict.py                   # Inference on images/directories/webcam
├── drone_detection.ipynb        # Interactive walkthrough notebook
├── requirements.txt             # Python dependencies
├── README.md                    # This file
│
├── checkpoints/                 # Saved model weights (auto-created)
│   ├── best_model.pth           # Best checkpoint by validation accuracy
│   └── last_model.pth           # Final epoch checkpoint
│
├── outputs/                     # Results and visualizations (auto-created)
│   ├── training_curves.png      # Loss and accuracy curves
│   ├── confusion_matrix.png     # Training confusion matrix
│   ├── roc_curve.png            # ROC curve
│   ├── training_history.csv     # Metrics per epoch
│   ├── eda/                     # Exploratory data analysis
│   │   ├── class_distribution.png
│   │   └── sample_grid.png
│   └── eval/                    # Evaluation results
│       ├── confusion_matrix_eval.png
│       ├── roc_pr_eval.png
│       ├── gradcam.png
│       └── confidence_distribution.png
│
├── logs/
│   └── training.log             # Full training logs with data leakage check
│
└── data_split/                  # Auto-split dataset (after data_prep.py)
    ├── train/
    │   ├── Aeroplanes/
    │   ├── Birds/
    │   └── Drones/
    └── val/
        ├── Aeroplanes/
        ├── Birds/
        └── Drones/
```

## Architecture

```
Input Image (224 x 224 x 3)
    |
    v
EfficientNet-B0 Backbone (ImageNet pretrained)
[7 MBConv blocks + Squeeze-Excitation modules]
    |
    v
Adaptive Average Pooling -> (1280,)
    |
    v
+--------------------------------+
| Regularized Classifier Head    |
| Dropout(0.5)                   |
| Linear(1280 -> 128)            |
| ReLU activation                |
| Dropout(0.3)                   |
| Linear(128 -> 3)               |
+--------------------------------+
    |
    v
Softmax -> [P(Aeroplanes), P(Birds), P(Drones)]
```

| Component | Value |
|-----------|-------|
| Backbone | Frozen (feature extraction only) |
| Trainable Parameters | ~164K |
| Hidden Layer Size | 128 |
| Dropout Rates | 0.5, 0.3 |
| Input Normalization | ImageNet statistics |

## Setup and Installation

### Requirements

- Python 3.9 or higher
- GPU with CUDA support (recommended: GTX 1060+ or RTX series)
- 8GB+ RAM
- 4GB+ storage for dataset and checkpoints

### Installation Steps

1. Create and activate virtual environment:

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. For GPU acceleration (CUDA 12.1):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## Usage

### Complete Pipeline Execution

Step 1: Prepare and inspect the dataset

```bash
python data_prep.py --data_dir BirdVsDroneVsAirplane --split --split_dest data_split --validate
```

This will:
- Validate and remove corrupted images
- Auto-split into train/val sets (85/15 ratio)
- Generate class distribution and sample grid plots
- Output dataset statistics to console

Step 2: Train the model

```bash
python train.py --data_dir data_split --epochs 30 --batch_size 32
```

Default hyperparameters:
- Learning rate: 1e-3
- Weight decay: 1e-3
- Label smoothing: 0.1
- Early stopping patience: 5
- Scheduler: cosine annealing

Step 3: Evaluate on validation set

```bash
python evaluate.py --checkpoint checkpoints/best_model.pth --data_dir data_split/val --gradcam
```

Step 4: Run inference

```bash
python predict.py --checkpoint checkpoints/best_model.pth --input path/to/image.jpg
```

## Training

### Command Reference

```bash
python train.py \
  --data_dir data_split \
  --epochs 30 \
  --batch_size 32 \
  --lr 1e-3 \
  --weight_decay 1e-3 \
  --label_smoothing 0.1 \
  --scheduler cosine \
  --output_dir outputs \
  --checkpoint_dir checkpoints
```

### Hyperparameter Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--data_dir` | `./data` | Dataset root containing train/val subdirectories |
| `--epochs` | `30` | Maximum training epochs |
| `--batch_size` | `32` | Batch size for training |
| `--lr` | `1e-3` | Initial learning rate for classifier head |
| `--weight_decay` | `1e-3` | L2 regularization coefficient |
| `--label_smoothing` | `0.1` | Label smoothing parameter (0-1) |
| `--scheduler` | `cosine` | Learning rate scheduler: cosine or plateau |
| `--no_freeze` | (flag) | Unfreeze backbone for full fine-tuning (not recommended) |
| `--output_dir` | `./outputs` | Directory for plots and training history |
| `--checkpoint_dir` | `./checkpoints` | Directory for model checkpoints |

### Training Process

The training pipeline executes the following steps:

1. Automatic data leakage detection between train/val splits
2. Dataset loading with RobustImageFolder for corrupted file handling
3. Aggressive data augmentation on training data
4. Frozen backbone feature extraction
5. Optimized classifier head training with AdamW optimizer
6. Learning rate scheduling with cosine annealing
7. Gradient clipping (max norm 1.0) for stable training
8. Early stopping based on validation loss (patience 5)
9. Best model checkpoint saved on validation accuracy improvement
10. Final evaluation metrics and visualization plots

### Training Outputs

Generated files in the outputs directory:

- `training_curves.png`: Loss and accuracy curves for train/val splits
- `confusion_matrix.png`: Training set confusion matrix
- `roc_curve.png`: ROC curve for validation set
- `training_history.csv`: Per-epoch metrics export
- `logs/training.log`: Complete training log with data leakage check results

## Evaluation

### Command Reference

```bash
python evaluate.py \
  --checkpoint checkpoints/best_model.pth \
  --data_dir data_split/val \
  --output_dir outputs/eval \
  --gradcam
```

### Evaluation Metrics

The evaluation script generates:

- Accuracy: Overall classification accuracy
- ROC-AUC: Area under the receiver operating characteristic curve
- Average Precision: Per-class average precision score
- Confusion Matrix: Normalized and raw counts
- Classification Report: Per-class precision, recall, F1-score

### Output Files

Saved to `outputs/eval/`:

| File | Description |
|------|-------------|
| `confusion_matrix_eval.png` | Normalized and raw confusion matrices |
| `roc_pr_eval.png` | ROC and Precision-Recall curves |
| `gradcam.png` | Grad-CAM attention visualizations (16 samples) |
| `confidence_distribution.png` | Per-class confidence score distribution |

## Inference

### Single Image Prediction

```bash
python predict.py --checkpoint checkpoints/best_model.pth --input path/to/image.jpg
```

Output format:
```
Image: path/to/image.jpg
Predicted class: Drones
Confidence: 0.9847
Inference time: 8.3 ms

Top-3 predictions:
  1. Drones        (0.9847)
  2. Birds         (0.0142)
  3. Aeroplanes    (0.0011)
```

### Batch Prediction

Predict on all images in a directory and save results to CSV:

```bash
python predict.py \
  --checkpoint checkpoints/best_model.pth \
  --input data_split/val/Drones \
  --save_csv results.csv
```

### Real-time Webcam Inference

```bash
python predict.py --checkpoint checkpoints/best_model.pth --webcam
```

Displays live predictions with bounding box overlay. Press 'q' to exit.

### Video File Inference

```bash
python predict.py \
  --checkpoint checkpoints/best_model.pth \
  --video path/to/video.mp4
```

Outputs annotated video with predictions at 30 FPS.

## Expected Results

Performance metrics after training on the full dataset with regularization:

| Metric | Expected Range |
|--------|----------------|
| Validation Accuracy | 85-92% |
| ROC-AUC | 0.90-0.96 |
| Average Precision | 0.88-0.94 |
| Inference Latency (GPU) | <10ms |
| Inference Latency (CPU) | 30-50ms |

Performance varies based on:
- Dataset quality and class imbalance
- Hardware specifications (GPU compute capability)
- Batch size during inference
- Image resolution and preprocessing

## Implementation Details

### Regularization Stack

The model implements multiple complementary regularization techniques:

1. **Frozen Backbone**: Eliminates overfitting to training data distribution
2. **Reduced Capacity**: 128-dimensional hidden layer vs. typical 256-512
3. **Heavy Dropout**: 0.5 input dropout, 0.3 output dropout on head
4. **Label Smoothing**: Prevents logit explosion and overconfidence
5. **Weight Decay**: Strong L2 penalty (1e-3) on head parameters
6. **Data Augmentation**: Geometric and photometric transformations
7. **Early Stopping**: Monitored on validation loss with patience 5
8. **Gradient Clipping**: Stability during backpropagation

### Model Architecture

EfficientNet-B0 backbone:
- 7 MBConv blocks with squeeze-excitation modules
- Progressive scaling of width, depth, resolution
- ImageNet pretrained weights frozen
- Output: 1280-dimensional feature vector

Classifier head:
- Input: 1280 dimensions
- Dropout: 0.5 probability
- Hidden: 128 dimensions with ReLU activation
- Dropout: 0.3 probability
- Output: 3-class softmax

### Data Preprocessing

Training transformations:
- Random crop (224x224 from 272x272)
- Random horizontal/vertical flip
- Random rotation (0-30 degrees)
- Random perspective warp
- Gaussian blur
- Color jitter (brightness, contrast, saturation, hue)
- Random grayscale conversion
- Random erasing (coarse dropout)

Validation/test transformations:
- Center crop (224x224)
- No augmentation
- ImageNet normalization

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Validation accuracy above 95% | Check logs/training.log for data leakage warnings; verify dataset splits |
| Validation accuracy below 80% | Try unfreezing last backbone layers with lower learning rate (1e-5) |
| CUDA out of memory | Reduce batch_size to 16 or 8; enable gradient checkpointing |
| Missing val/ directory | Run data_prep.py with --split flag; ensure proper directory structure |
| Data leakage detected | Remove duplicate files, re-split dataset, restart training |
| Slow inference speed | Use GPU for inference; reduce input resolution to 192x192 |
| Poor webcam detection | Ensure adequate lighting; check device index (--webcam_device 0) |

## References

- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML.
- [Kaggle Drone Detection Dataset](https://www.kaggle.com/datasets/maryamlsgumel/drone-detection-dataset)

## License

This project is released under the MIT License. See LICENSE file for full details.

## Citation

If you use this project in your research, please cite:

```
@misc{drone-detection-efficientnet,
  author = {Your Name},
  title = {Drone Detection: Multi-class Classification with EfficientNet-B0},
  year = {2024},
  url = {https://github.com/yourusername/drone-detection}
}

