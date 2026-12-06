from pathlib import Path
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLIT_FILE = PROJECT_ROOT / "Data" / "processed" / "split.csv"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15
RANDOM_SEED = 42

CLASS_NAMES = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy Leaf",
    "Tungro Virus",
]


# ============================================================
# Reproducibility
# ============================================================

tf.keras.utils.set_random_seed(RANDOM_SEED)


# ============================================================
# GPU check
# ============================================================

print("=" * 60)
print("Rice Leaf Disease - MobileNetV2 Fine-Tuning")
print("=" * 60)

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("\nGPU detected:")
    for gpu in gpus:
        print(f"  {gpu}")
else:
    print("\nWARNING: No GPU detected.")


# ============================================================
# Load split
# ============================================================

print("\nLoading split.csv...")

df = pd.read_csv(SPLIT_FILE)

print(f"Total images: {len(df)}")


# ============================================================
# Convert relative paths to absolute paths
# ============================================================

df["full_path"] = df["path"].apply(
    lambda path: PROJECT_ROOT / path
)


# ============================================================
# Check files
# ============================================================

missing_files = df[
    ~df["full_path"].apply(lambda path: path.exists())
]

if not missing_files.empty:
    print("\nMissing files:")
    print(
        missing_files[
            ["path", "class", "split"]
        ].to_string(index=False)
    )

    raise FileNotFoundError(
        f"{len(missing_files)} image files are missing."
    )

print("All image files found.")


# ============================================================
# Convert class names to integer labels
# ============================================================

class_to_index = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}

df["label"] = df["class"].map(class_to_index)

if df["label"].isna().any():
    raise ValueError("Unknown class found in split.csv.")


# ============================================================
# Create datasets
# ============================================================

def load_image(path, label):
    """Load and preprocess one image."""

    image = tf.io.read_file(path)

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False,
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        IMAGE_SIZE,
    )

    image = tf.cast(image, tf.float32)

    return image, label


def create_dataset(dataframe, training=False):
    """Create a tf.data.Dataset from dataframe."""

    paths = dataframe["full_path"].astype(str).values
    labels = dataframe["label"].astype(np.int32).values

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=RANDOM_SEED,
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "validation"].copy()
test_df = df[df["split"] == "test"].copy()

print("\nDataset:")
print(f"  Training:   {len(train_df)}")
print(f"  Validation: {len(val_df)}")
print(f"  Test:       {len(test_df)}")

train_ds = create_dataset(
    train_df,
    training=True,
)

val_ds = create_dataset(
    val_df,
    training=False,
)

test_ds = create_dataset(
    test_df,
    training=False,
)


# ============================================================
# Build MobileNetV2
# ============================================================

print("\nBuilding MobileNetV2 fine-tuning model...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3),
    include_top=False,
    weights="imagenet",
)


# ============================================================
# Fine-tuning configuration
# ============================================================

# Freeze the lower layers.
# Only the upper layers will be fine-tuned.

base_model.trainable = True

FINE_TUNE_FROM = len(base_model.layers) - 30

for layer in base_model.layers[:FINE_TUNE_FROM]:
    layer.trainable = False


print("\nFine-tuning configuration:")
print(f"  Total MobileNetV2 layers: {len(base_model.layers)}")
print(f"  Fine-tuning from layer:   {FINE_TUNE_FROM}")
print(
    f"  Trainable MobileNetV2 layers: "
    f"{sum(layer.trainable for layer in base_model.layers)}"
)


# ============================================================
# Build classification model
# ============================================================

inputs = layers.Input(
    shape=(*IMAGE_SIZE, 3)
)

# MobileNetV2 expects pixels in [-1, 1].
x = layers.Rescaling(
    scale=1 / 127.5,
    offset=-1,
)(inputs)

x = base_model(
    x,
    training=False,
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(
    0.3
)(x)

outputs = layers.Dense(
    len(CLASS_NAMES),
    activation="softmax",
)(x)

model = models.Model(
    inputs,
    outputs,
)


# ============================================================
# Compile
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)


# ============================================================
# Model summary
# ============================================================

print("\nModel architecture:")
model.summary()


# ============================================================
# Training
# ============================================================

print("\nStarting fine-tuning...")
print(f"Epochs: {EPOCHS}")
print("=" * 60)

start_time = time.time()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
)

training_time = time.time() - start_time


# ============================================================
# Save model
# ============================================================

model_path = MODEL_DIR / "mobilenetv2_finetuned.keras"

model.save(model_path)


# ============================================================
# Save training history
# ============================================================

history_df = pd.DataFrame(
    history.history
)

history_path = (
    RESULTS_DIR
    / "mobilenetv2_finetuned_history.csv"
)

history_df.to_csv(
    history_path,
    index=False,
)


# ============================================================
# Training results
# ============================================================

best_epoch = (
    history_df["val_accuracy"].idxmax()
    + 1
)

best_val_accuracy = (
    history_df["val_accuracy"].max()
)

final_val_accuracy = (
    history_df["val_accuracy"].iloc[-1]
)

print("\nSaved:")
print(f"  {model_path}")
print(f"  {history_path}")

print("\n" + "=" * 60)
print("Fine-Tuning Complete")
print("=" * 60)

print(f"Training time:          {training_time:.2f} seconds")
print(
    f"Best validation accuracy: "
    f"{best_val_accuracy:.4f}"
)
print(f"Best epoch:             {best_epoch}")
print(
    f"Final validation accuracy: "
    f"{final_val_accuracy:.4f}"
)


# ============================================================
# Validation evaluation
# ============================================================

print("\nCalculating validation metrics...")

y_true = []
y_pred = []

for images, labels in val_ds:
    predictions = model.predict(
        images,
        verbose=0,
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1,
    )

    y_true.extend(
        labels.numpy()
    )

    y_pred.extend(
        predicted_classes
    )


# ============================================================
# Classification report
# ============================================================

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report).transpose()

report_path = (
    RESULTS_DIR
    / "mobilenetv2_finetuned_classification_report.csv"
)

report_df.to_csv(
    report_path
)


print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0,
    )
)


# ============================================================
# Confusion matrix
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
)

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES,
)

cm_path = (
    RESULTS_DIR
    / "mobilenetv2_finetuned_confusion_matrix.csv"
)

cm_df.to_csv(
    cm_path
)

print("Confusion Matrix:")
print(cm)


# ============================================================
# Final saved files
# ============================================================

print("\nSaved:")
print(f"  {model_path}")
print(f"  {history_path}")
print(f"  {report_path}")
print(f"  {cm_path}")

print("\nFine-tuning experiment complete.")