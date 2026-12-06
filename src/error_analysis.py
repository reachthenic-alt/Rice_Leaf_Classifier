from pathlib import Path

import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLIT_FILE = PROJECT_ROOT / "Data" / "processed" / "split.csv"
MODEL_FILE = PROJECT_ROOT / "models" / "mobilenetv2_transfer.keras"
RESULTS_DIR = PROJECT_ROOT / "results"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

CLASS_NAMES = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy Leaf",
    "Tungro Virus",
]


# ============================================================
# Load validation data
# ============================================================

print("=" * 60)
print("Validation Error Analysis")
print("=" * 60)

split_df = pd.read_csv(SPLIT_FILE)

val_df = split_df[
    split_df["split"] == "validation"
].copy().reset_index(drop=True)

print(f"Validation images: {len(val_df)}")

class_to_index = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}

val_df["label"] = val_df["class"].map(class_to_index)

print("\nValidation class distribution:")
print(
    val_df["class"]
    .value_counts()
    .sort_index()
)


# ============================================================
# Load images into NumPy array
# ============================================================

print("\nLoading validation images...")

X_val = []
y_val = []

for i, row in val_df.iterrows():

    image_path = row["path"]

    image = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    # Keep values in 0-255 range.
    # MobileNetV2 transfer model performs
    # its own preprocessing internally.
    image = tf.cast(
        image,
        tf.float32
    )

    X_val.append(
        image.numpy()
    )

    y_val.append(
        row["label"]
    )

X_val = np.array(
    X_val,
    dtype=np.float32
)

y_val = np.array(
    y_val,
    dtype=np.int32
)

print(f"X_val shape: {X_val.shape}")
print(f"y_val shape: {y_val.shape}")
print(
    f"Pixel range: "
    f"{X_val.min():.1f} - {X_val.max():.1f}"
)


# ============================================================
# Load model
# ============================================================

print("\nLoading model...")

model = tf.keras.models.load_model(
    MODEL_FILE
)

print("Model loaded successfully.")


# ============================================================
# Run predictions
# ============================================================

print("\nRunning validation predictions...")

probabilities = model.predict(
    X_val,
    batch_size=BATCH_SIZE,
    verbose=1
)

predicted_labels = np.argmax(
    probabilities,
    axis=1
)

confidence = np.max(
    probabilities,
    axis=1
)


# ============================================================
# Build prediction table
# ============================================================

results_df = val_df[
    ["path", "class"]
].copy()

results_df.rename(
    columns={
        "class": "true_class"
    },
    inplace=True
)

results_df["true_label"] = y_val

results_df["predicted_label"] = (
    predicted_labels
)

results_df["predicted_class"] = [
    CLASS_NAMES[label]
    for label in predicted_labels
]

results_df["confidence"] = confidence

results_df["correct"] = (
    results_df["true_label"]
    == results_df["predicted_label"]
)


# ============================================================
# Save all predictions
# ============================================================

all_predictions_file = (
    RESULTS_DIR
    / "validation_predictions.csv"
)

results_df.to_csv(
    all_predictions_file,
    index=False
)

print(
    "\nSaved all predictions to:"
)

print(all_predictions_file)


# ============================================================
# Extract misclassified images
# ============================================================

misclassified_df = results_df[
    ~results_df["correct"]
].copy()

misclassified_df = (
    misclassified_df
    .sort_values(
        "confidence",
        ascending=False
    )
)

misclassified_file = (
    RESULTS_DIR
    / "validation_misclassifications.csv"
)

misclassified_df.to_csv(
    misclassified_file,
    index=False
)

print(
    "\nSaved misclassified images to:"
)

print(misclassified_file)


# ============================================================
# Validation summary
# ============================================================

correct_count = int(
    results_df["correct"].sum()
)

total_count = len(
    results_df
)

incorrect_count = (
    total_count
    - correct_count
)

accuracy = (
    correct_count
    / total_count
)

print("\n" + "=" * 60)
print("Validation Summary")
print("=" * 60)

print(
    f"Total validation images : {total_count}"
)

print(
    f"Correct predictions     : {correct_count}"
)

print(
    f"Incorrect predictions   : {incorrect_count}"
)

print(
    f"Accuracy                : {accuracy:.4f}"
)


# ============================================================
# Confusion matrix
# ============================================================

cm = confusion_matrix(
    y_val,
    predicted_labels,
    labels=range(len(CLASS_NAMES))
)

print("\nConfusion Matrix:")

print(cm)


# ============================================================
# Classification report
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_val,
        predicted_labels,
        target_names=CLASS_NAMES,
        digits=4
    )
)


# ============================================================
# Misclassification patterns
# ============================================================

print("\n" + "=" * 60)
print("Misclassification Patterns")
print("=" * 60)

error_pairs = (
    misclassified_df
    .groupby(
        [
            "true_class",
            "predicted_class"
        ]
    )
    .size()
    .reset_index(
        name="count"
    )
    .sort_values(
        "count",
        ascending=False
    )
)

if len(error_pairs) > 0:
    print(
        error_pairs.to_string(
            index=False
        )
    )
else:
    print("No misclassifications found.")


# ============================================================
# Confidence statistics
# ============================================================

print("\n" + "=" * 60)
print("Confidence Statistics")
print("=" * 60)

print(
    f"Average confidence (all)       : "
    f"{results_df['confidence'].mean():.4f}"
)

if results_df["correct"].any():

    print(
        f"Average confidence (correct)   : "
        f"{results_df.loc[results_df['correct'], 'confidence'].mean():.4f}"
    )

if (~results_df["correct"]).any():

    print(
        f"Average confidence (incorrect) : "
        f"{results_df.loc[~results_df['correct'], 'confidence'].mean():.4f}"
    )


print("\nError analysis complete.")