# Rice Leaf Classifier

## 1. Overview

A reproducible 4-class rice leaf image classification research project comparing a custom convolutional neural network (Baseline CNN) against MobileNetV2 transfer-learning approaches.

Classes:

1. **Bacterial Leaf Blight**
2. **Brown Spot**
3. **Healthy Leaf**
4. **Tungro Virus**

**Objective:** Develop and evaluate a reproducible image-classification pipeline—including duplicate/conflict cleaning, stratified splitting, error analysis, image-quality analysis, and controlled ablation experiments—and evaluate the final selected model once on a held-out test set.

---

## 2. Dataset

Summary of the dataset recorded in `Data/processed/manifest.csv` and `Data/processed/conflicts.csv`:

| Item | Count |
|---|---:|
| Raw images | 1,560 |
| Valid RGB images | 1,560 |
| Unique SHA-256 hashes | 1,451 |
| Same-class duplicate files excluded | 87 |
| Cross-class conflict files excluded | 44 |
| **Final usable images** | **1,429** |

Final usable class distribution:

| Class | Usable Images |
|---|---:|
| Bacterial Leaf Blight | 335 |
| Brown Spot | 347 |
| Healthy Leaf | 252 |
| Tungro Virus | 495 |
| **Total** | **1,429** |

Raw image files under `Data/raw/` were not modified or deleted.

---

## 3. Data Cleaning

Dataset cleaning was performed by `src/inspect_data.py`:

- **Image validity inspection:** Every image under `Data/raw/` was verified using Pillow (`Image.verify()`), confirming 1,560 valid RGB images.
- **SHA-256 duplicate detection:** File hashes were computed for all valid images, identifying 1,451 unique hashes (76 same-class duplicate groups and 22 cross-class conflict groups).
- **Same-class duplicate handling:** One deterministic representative per same-class duplicate group was retained (`status = keep`) and 87 extra copies were marked `duplicate`.
- **Cross-class label conflict handling:** All 44 files involved in cross-class hash conflicts were recorded in `Data/processed/conflicts.csv` and marked `conflict` in `Data/processed/manifest.csv`.
- **Manifest-based construction:** Excluded files were omitted from `Data/processed/manifest.csv` (`status == "keep"`) and `Data/processed/split.csv` rather than modifying the raw dataset.

---

## 4. Dataset Split

The 1,429 usable images were split via stratified sampling with fixed random seed `42` (`src/split_data.py`, 70% train / 15% validation / 15% test):

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Bacterial Leaf Blight | 234 | 50 | 51 | 335 |
| Brown Spot | 242 | 52 | 53 | 347 |
| Healthy Leaf | 176 | 37 | 39 | 252 |
| Tungro Virus | 346 | 74 | 75 | 495 |
| **Total** | **998** | **213** | **218** | **1,429** |

**The test set remained completely untouched until final model selection.** All model selection, hyperparameter choices, and ablation comparisons were made strictly using the training and validation splits.

---

## 5. Preprocessing

Preprocessing used by the final selected champion model (`src/train_mobilenet.py` and `src/evaluate_final_test.py`):

- Decode RGB image (`tf.io.decode_image(..., channels=3, expand_animations=False)`)
- Direct resize to `224 × 224` (`tf.image.resize`)
- Cast to `float32` (`[0, 255]` range) followed by in-model `Rescaling(scale=1.0 / 127.5, offset=-1)` mapping pixel intensities to `[-1, 1]` for MobileNetV2
- Batch size: `16`

---

## 6. Models and Experiments

Validation results across all five experiments (see `results/final_model_comparison.csv`):

| Model | Best Val Accuracy | Final Val Accuracy | Macro F1 | Status |
|---|---:|---:|---:|---|
| Baseline CNN | 84.98% | 82.16% | 83.65% | baseline |
| **MobileNetV2 transfer** | **87.32%** | **86.85%** | **87.47%** | **SELECTED** |
| MobileNetV2 fine-tuned | 85.45% | 85.45% | 85.66% | rejected |
| MobileNetV2 geometry augmentation | 85.92% | 84.98% | 85.78% | rejected |
| MobileNetV2 aspect-preserving | 85.45% | 84.98% | 85.89% | rejected |

**MobileNetV2 transfer learning (`models/mobilenetv2_transfer.keras`) was selected as the final model** based on having the highest best validation accuracy (87.32%), highest final validation accuracy (86.85%), and highest validation macro F1 (87.47%).

---

## 7. Final Model

- **Backbone:** `MobileNetV2` (`weights="imagenet"`, `include_top=False`, `base_model.trainable = False`)
- **Classifier head:**
  - `GlobalAveragePooling2D()`
  - `Dropout(0.3)`
  - `Dense(4, activation="softmax")`
- **Optimizer:** `Adam`
- **Learning rate:** `0.001`
- **Loss:** `sparse_categorical_crossentropy`
- **Epochs:** `15`
- **Batch size:** `16`
- **Input shape:** `224 × 224 × 3`

---

## 8. Final Test Results

Evaluated once after final model selection on the held-out 218-image test split (`results/final_test_classification_report.csv`, `results/final_test_confusion_matrix.csv`):

- **Correct predictions:** 189 / 218
- **Errors:** 29 / 218
- **Test accuracy:** **86.70%**
- **Macro precision:** **87.38%**
- **Macro recall:** **86.52%**
- **Macro F1:** **86.91%**
- **Weighted precision:** **86.90%**
- **Weighted recall:** **86.70%**
- **Weighted F1:** **86.77%**

Per-class test performance:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Bacterial Leaf Blight | 76.92% | 78.43% | 77.67% | 51 |
| Brown Spot | 96.08% | 92.45% | 94.23% | 53 |
| Healthy Leaf | 91.89% | 87.18% | 89.47% | 39 |
| Tungro Virus | 84.62% | 88.00% | 86.27% | 75 |

Final test confusion matrix (rows = true class, columns = predicted class):

| True \ Predicted | Bacterial Leaf Blight | Brown Spot | Healthy Leaf | Tungro Virus |
|---|---:|---:|---:|---:|
| **Bacterial Leaf Blight** | 40 | 2 | 2 | 7 |
| **Brown Spot** | 1 | 49 | 1 | 2 |
| **Healthy Leaf** | 2 | 0 | 34 | 3 |
| **Tungro Virus** | 9 | 0 | 0 | 66 |

---

## 9. Validation vs Test Generalization

| Metric | Validation | Final Test | Difference (Test − Val) |
|---|---:|---:|---:|
| Best validation accuracy vs Test accuracy | 87.32% | 86.70% | **-0.63 percentage points** |
| Final validation accuracy vs Test accuracy | 86.85% | 86.70% | **-0.16 percentage points** |
| Macro F1 | 87.47% | 86.91% | **-0.56 percentage points** |

The small difference between validation and held-out test metrics indicates consistent generalization on the unseen test split, though the model still exhibits meaningful class-level confusion between Bacterial Leaf Blight and Tungro Virus.

---

## 10. Error Analysis

The dominant remaining confusion pattern is bidirectional confusion between **Bacterial Leaf Blight** and **Tungro Virus**:

- **Validation (`n = 213`, 28 total errors):**
  - `Tungro Virus → Bacterial Leaf Blight`: **11**
  - `Bacterial Leaf Blight → Tungro Virus`: **5**
  - Total BLB/Tungro confusion: **16** (57.1% of validation errors)
- **Final Test (`n = 218`, 29 total errors):**
  - `Tungro Virus → Bacterial Leaf Blight`: **9**
  - `Bacterial Leaf Blight → Tungro Virus`: **7**
  - Total BLB/Tungro confusion: **16** (55.2% of test errors)

Image-quality analysis (`src/analyze_image_quality.py`, `results/image_quality_analysis.csv`) observed strong aspect-ratio and source-dimension differences between classes (e.g., `1600×1200` images comprised 48.1% of train/val Tungro images and 0% of BLB, and 10/11 validation `Tungro → BLB` errors occurred on portrait images). While visual symptom overlap and dataset/source variation are plausible contributors to this confusion, they are not proven causal explanations.

---

## 11. Controlled Experiment Findings

Three follow-up experiments on MobileNetV2 were tested against the frozen transfer-learning champion on the validation set and rejected:

- **MobileNetV2 fine-tuning (`src/train_mobilenet_finetune.py`):** Unfreezing the upper 30 layers with learning rate `1e-5` did not outperform frozen transfer learning (best val accuracy 85.45%, macro F1 85.66%).
- **Geometric augmentation (`src/train_mobilenet_geometry_aug.py`):** Training-time `RandomFlip("horizontal")`, `RandomRotation(0.05)`, and `RandomZoom((-0.10, 0.10))` lowered validation performance (best val accuracy 85.92%, macro F1 85.78%) and shifted errors between BLB and Tungro (`Tungro → BLB`: 11 → 15; `BLB → Tungro`: 5 → 1; total remained 16).
- **Aspect-ratio-preserving preprocessing (`src/train_mobilenet_aspect_preserving.py`):** Replacing direct `224×224` resizing with `tf.image.resize_with_pad` lowered validation performance (best val accuracy 85.45%, macro F1 85.89%) and did not resolve `Tungro → BLB` confusion (`Tungro → BLB` remained 11; `BLB → Tungro`: 4; total 15).

Accordingly, the original frozen MobileNetV2 preprocessing pipeline was retained.

---

## 12. Limitations

- **Moderate dataset size:** 1,429 usable images across 4 classes.
- **Class imbalance:** Usable counts range from 252 (Healthy Leaf) to 495 (Tungro Virus).
- **Multi-source image variation:** Different image dimension/aspect-ratio subsets appear across classes (e.g., `1200×1600`/`1600×1200` vs portrait field images).
- **Persistent BLB/Tungro visual overlap:** Accounts for over half of both validation (16/28) and test (16/29) errors.
- **Limited validation and test sample sizes:** 213 validation images and 218 test images limit statistical power for subgroup comparisons.
- **Scope of image-quality metrics:** Global grayscale statistics (brightness, contrast, resolution, aspect ratio) cannot fully explain visual or spatial causes of classification errors.
- **No external validation:** No independent external dataset outside this repository's collection was evaluated.

---

## 13. Reproducibility

Raw dataset images (`Data/raw/`) and trained model binaries (`models/*.keras`) are excluded from Git tracking. With the raw dataset placed under `Data/raw/` (one subfolder per class):

1. **Create and activate a Python environment (Python 3.13):**
   ```bash
   python3 -m venv tf-env313
   source tf-env313/bin/activate
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Inspect raw images and build the cleaned manifest (`Data/processed/manifest.csv`, `Data/processed/conflicts.csv`):**
   ```bash
   python src/inspect_data.py
   ```
4. **Create the stratified train/validation/test split (`Data/processed/split.csv`, seed `42`):**
   ```bash
   python src/split_data.py
   python src/data_loader.py
   ```
5. **Train the Baseline CNN and MobileNetV2 transfer-learning champion:**
   ```bash
   python src/train_baseline.py
   python src/train_mobilenet.py
   ```
6. **Reproduce ablation experiments and analyses:**
   ```bash
   python src/train_mobilenet_finetune.py
   python src/error_analysis.py
   python src/visualize_errors.py
   python src/analyze_image_quality.py
   python src/train_mobilenet_geometry_aug.py
   python src/train_mobilenet_aspect_preserving.py
   ```
7. **Reproduce final test evaluation and summary figures:**
   ```bash
   python src/evaluate_final_test.py
   python src/create_final_visualizations.py
   ```

---

## 14. Project Structure

```text
Rice_Leaf_Classifier/
├── Data/
│   └── processed/
│       ├── conflicts.csv
│       ├── manifest.csv
│       └── split.csv
├── docs/
│   └── final_experiment_summary.md
├── models/                                  # Local only (ignored by Git)
├── notebooks/
│   └── 02_baseline_analysis.ipynb
├── results/                                 # Metrics, predictions, and figures
├── src/
│   ├── inspect_data.py
│   ├── split_data.py
│   ├── data_loader.py
│   ├── train_baseline.py
│   ├── train_mobilenet.py
│   ├── train_mobilenet_finetune.py
│   ├── error_analysis.py
│   ├── visualize_errors.py
│   ├── analyze_image_quality.py
│   ├── train_mobilenet_geometry_aug.py
│   ├── train_mobilenet_aspect_preserving.py
│   ├── evaluate_final_test.py
│   └── create_final_visualizations.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 15. Final Conclusion

Frozen ImageNet MobileNetV2 transfer learning (`models/mobilenetv2_transfer.keras`) was the strongest configuration evaluated across all controlled validation experiments and achieved **86.70% test accuracy** and **86.91% test macro F1** on the held-out 218-image test set. Its generalization gap relative to validation is small (`-0.63` pp vs best validation accuracy, `-0.56` pp vs validation macro F1), and the principal remaining weakness is bidirectional confusion between Bacterial Leaf Blight and Tungro Virus (16 of 29 test errors).
