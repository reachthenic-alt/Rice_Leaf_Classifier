# Rice Leaf Classifier

A personal machine learning research project for classifying rice leaf images into four categories using convolutional neural networks and transfer learning.

## Classes

The classifier recognizes four classes:

1. Bacterial Leaf Blight
2. Brown Spot
3. Healthy Leaf
4. Tungro Virus

## Dataset

The original dataset contains 1,560 valid RGB images.

After duplicate and label-conflict analysis:

- 1,451 unique image hashes
- 76 same-class duplicate groups
- 22 cross-class conflict groups
- 87 duplicate files excluded
- 44 conflict files excluded
- 1,429 usable images

Final usable class distribution:

| Class | Images |
|---|---:|
| Bacterial Leaf Blight | 335 |
| Brown Spot | 347 |
| Healthy Leaf | 252 |
| Tungro Virus | 495 |
| **Total** | **1,429** |

The raw dataset is intentionally excluded from this repository because of its size.

## Data Split

The cleaned dataset was split using stratified sampling with a fixed random seed of 42.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Bacterial Leaf Blight | 234 | 50 | 51 |
| Brown Spot | 242 | 52 | 53 |
| Healthy Leaf | 176 | 37 | 39 |
| Tungro Virus | 346 | 74 | 75 |
| **Total** | **998** | **213** | **218** |

The test set is kept separate during model development and experiment selection.

## Experiments

The project currently contains three model experiments.

### 1. Baseline CNN

A custom convolutional neural network was trained from scratch.

- Input size: 224 × 224
- Parameters: 12,938,948
- Epochs: 15
- Best validation accuracy: **84.98%**
- Macro F1-score: **83.65%**

### 2. MobileNetV2 Transfer Learning

MobileNetV2 pretrained on ImageNet was used as a frozen feature extractor with a new classification head.

- Input size: 224 × 224
- Total parameters: 2,263,108
- Trainable parameters: 5,124
- Epochs: 15
- Best validation accuracy: **87.32%**
- Macro F1-score: **87.47%**

This is currently the strongest model in the project.

### 3. MobileNetV2 Fine-Tuning

The upper portion of MobileNetV2 was unfrozen and trained with a lower learning rate.

- Fine-tuned MobileNetV2 layers: 30
- Learning rate: `1e-5`
- Epochs: 15
- Best validation accuracy: **85.45%**
- Macro F1-score: approximately **86%**

Fine-tuning did not improve over the frozen transfer-learning model and showed stronger signs of overfitting.

## Error Analysis

Validation error analysis was performed on the current best MobileNetV2 transfer-learning model.

The main confusion is between:

- Bacterial Leaf Blight
- Tungro Virus

The largest individual error pattern was:

**Tungro Virus → Bacterial Leaf Blight: 11 images**

Other errors were substantially smaller.

Visual inspection suggests that these errors are associated with genuine visual similarity between disease symptoms as well as variation in image composition, lighting, background, leaf orientation, and symptom visibility.

The next stage of the research is to quantify these image-quality and dataset characteristics before applying targeted augmentation.

## Project Pipeline

```text
Dataset Inspection
        ↓
Duplicate / Conflict Analysis
        ↓
Stratified Train / Validation / Test Split
        ↓
Data Loading Verification
        ↓
Baseline CNN
        ↓
Baseline Analysis
        ↓
MobileNetV2 Transfer Learning
        ↓
MobileNetV2 Fine-Tuning
        ↓
Validation Error Analysis
        ↓
Image / Dataset Quality Analysis
        ↓
Targeted Augmentation Experiment
        ↓
Final Model Selection
        ↓
Final Test Evaluation
```

## Project Structure

```text
Rice_Leaf_Classifier/
├── Data/
│   └── processed/
│       ├── conflicts.csv
│       ├── manifest.csv
│       └── split.csv
├── docs/
├── models/
│   ├── baseline_cnn.keras
│   ├── mobilenetv2_transfer.keras
│   └── mobilenetv2_finetuned.keras
├── notebooks/
│   └── 02_baseline_analysis.ipynb
├── results/
│   ├── classification reports
│   ├── confusion matrices
│   ├── training histories
│   └── validation error analysis
├── src/
│   ├── inspect_data.py
│   ├── split_data.py
│   ├── data_loader.py
│   ├── train_baseline.py
│   ├── train_mobilenet.py
│   ├── train_mobilenet_finetune.py
│   ├── error_analysis.py
│   └── visualize_errors.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Environment

The experiments were developed using:

- Python 3.13
- TensorFlow 2.21.0
- WSL2 Ubuntu
- NVIDIA RTX 5050 Laptop GPU
- CUDA-enabled TensorFlow environment

The project uses GPU acceleration for model training.

## Reproducibility

The dataset pipeline uses a fixed random seed of `42` for dataset splitting.

The raw dataset should be placed under:

```text
Data/raw/
```

The preprocessing and split scripts can then be used to regenerate the processed dataset metadata.

Trained model files and the raw image dataset are excluded from Git because of their size.

## Current Status

**In progress**

The current best model is MobileNetV2 with frozen ImageNet weights:

**87.32% best validation accuracy / 87.47% macro F1**

The next research step is dataset and image-quality analysis followed by a controlled targeted-augmentation experiment if the analysis provides evidence for it.
