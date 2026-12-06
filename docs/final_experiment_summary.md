# Final Experiment Summary — Rice Leaf Classifier

## 1. Research Objective
Build and systematically evaluate a reproducible 4-class rice leaf image classifier (`Bacterial Leaf Blight`, `Brown Spot`, `Healthy Leaf`, `Tungro Virus`) comparing a custom CNN baseline against frozen and modified MobileNetV2 transfer-learning pipelines, followed by a single held-out test evaluation of the selected champion model.

## 2. Dataset
- **Source:** 1,560 valid RGB images across 4 classes in `Data/raw/`.
- **Usable after cleaning:** 1,429 images (`Bacterial Leaf Blight: 335`, `Brown Spot: 347`, `Healthy Leaf: 252`, `Tungro Virus: 495`).

## 3. Cleaning
Using `src/inspect_data.py`:
- Verified all 1,560 image files with Pillow (`mode = RGB`).
- Computed SHA-256 hashes, finding 1,451 unique hashes.
- Excluded 87 same-class duplicate copies (keeping 1 deterministic representative per duplicate group).
- Excluded all 44 files from 22 cross-class label-conflict groups (`Data/processed/conflicts.csv`).
- Preserved raw files untouched and tracked exclusions via `Data/processed/manifest.csv`.

## 4. Split
Stratified split with fixed random seed `42` (`src/split_data.py`, `Data/processed/split.csv`):

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Bacterial Leaf Blight | 234 | 50 | 51 | 335 |
| Brown Spot | 242 | 52 | 53 | 347 |
| Healthy Leaf | 176 | 37 | 39 | 252 |
| Tungro Virus | 346 | 74 | 75 | 495 |
| **Total** | **998** | **213** | **218** | **1,429** |

The test split was held out until final model selection was complete.

## 5. Experiments
All experiments trained for 15 epochs with batch size `16` and seed `42` on the same 998-image training set and 213-image validation set:
1. **Baseline CNN (`src/train_baseline.py`):** Custom CNN trained from scratch (`224×224×3`).
2. **MobileNetV2 transfer (`src/train_mobilenet.py`):** Frozen ImageNet MobileNetV2 + `GlobalAveragePooling2D` + `Dropout(0.3)` + `Dense(4, softmax)`, `Adam(lr=0.001)`, direct `224×224` resize.
3. **MobileNetV2 fine-tuned (`src/train_mobilenet_finetune.py`):** Upper 30 layers of MobileNetV2 unfrozen with `lr=1e-5`.
4. **MobileNetV2 geometry augmentation (`src/train_mobilenet_geometry_aug.py`):** Frozen MobileNetV2 with training-only `RandomFlip("horizontal")`, `RandomRotation(0.05)`, and `RandomZoom((-0.10, 0.10))`.
5. **MobileNetV2 aspect-preserving (`src/train_mobilenet_aspect_preserving.py`):** Frozen MobileNetV2 with `tf.image.resize_with_pad(..., 224, 224)` replacing direct resize.

## 6. Model Comparison (Validation Set, `n = 213`)

| Model | Best Val Acc | Final Val Acc | Macro F1 | Status |
|---|---:|---:|---:|---|
| Baseline CNN | 84.98% | 82.16% | 83.65% | baseline |
| MobileNetV2 transfer | **87.32%** | **86.85%** | **87.47%** | **SELECTED** |
| MobileNetV2 fine-tuned | 85.45% | 85.45% | 85.66% | rejected |
| MobileNetV2 geometry augmentation | 85.92% | 84.98% | 85.78% | rejected |
| MobileNetV2 aspect-preserving | 85.45% | 84.98% | 85.89% | rejected |

## 7. Final Model Selection
`models/mobilenetv2_transfer.keras` was selected as the final model strictly from validation metrics (highest best validation accuracy, highest final validation accuracy, and highest validation macro F1). All three follow-up modifications (fine-tuning, post-resize geometric augmentation, and aspect-preserving resize-with-pad) scored lower on validation accuracy and macro F1.

## 8. Final Test Results (`models/mobilenetv2_transfer.keras`, `n = 218`)
- **Correct / Errors:** 189 / 29
- **Test Accuracy:** **86.70%**
- **Macro Precision / Recall / F1:** **87.38%** / **86.52%** / **86.91%**
- **Weighted Precision / Recall / F1:** **86.90%** / **86.70%** / **86.77%**
- **Per-class F1:** Bacterial Leaf Blight **77.67%** (`P=76.92%`, `R=78.43%`, `n=51`), Brown Spot **94.23%** (`P=96.08%`, `R=92.45%`, `n=53`), Healthy Leaf **89.47%** (`P=91.89%`, `R=87.18%`, `n=39`), Tungro Virus **86.27%** (`P=84.62%`, `R=88.00%`, `n=75`).
- **Generalization vs Validation:** `-0.63 pp` vs best validation accuracy (`87.32%`), `-0.16 pp` vs final validation accuracy (`86.85%`), `-0.56 pp` vs validation macro F1 (`87.47%`).

## 9. Error Analysis
- **Primary remaining failure mode:** Bidirectional `Bacterial Leaf Blight <-> Tungro Virus` confusion:
  - Validation: `11` Tungro → BLB + `5` BLB → Tungro = **16 / 28** errors (`57.1%`).
  - Test: `9` Tungro → BLB + `7` BLB → Tungro = **16 / 29** errors (`55.2%`).
- Image-quality analysis (`results/image_quality_analysis.csv`) identified class-level aspect-ratio and source-dimension differences (e.g., `1600×1200` subset in Tungro/Healthy vs portrait field photos in BLB), while neither geometric augmentation nor `resize_with_pad` reduced total BLB/Tungro confusion below 15–16 on validation.

## 10. Limitations
- Moderate dataset size (`1,429` usable images) and class imbalance (`252`–`495` per class).
- Multi-source image variation across classes.
- Persistent visual overlap between BLB and Tungro symptoms.
- Modest validation (`213`) and test (`218`) sample sizes.
- Global grayscale metrics cannot isolate foreground/background or localized lesion cues.
- No external out-of-distribution test dataset evaluated.

## 11. Final Conclusion
Frozen ImageNet `MobileNetV2` transfer learning (`models/mobilenetv2_transfer.keras`) was the best-performing model across controlled validation comparisons and generalized consistently to the held-out 218-image test set (`86.70%` accuracy, `86.91%` macro F1), with remaining errors concentrated in BLB vs Tungro discrimination.
