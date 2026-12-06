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

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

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
print("Rice Leaf Disease - MobileNetV2 Transfer Learning")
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

df = df[df["split"].isin(["train", "validation", "test"])].copy()

print(f"Total images: {len(df)}")


# ============================================================
# Convert paths to absolute paths
# ============================================================

df["path"] = df["path"].apply(
    lambda path: str(PROJECT_ROOT / path)
)

missing_files = df[
    ~df["path"].apply(lambda path: (PROJECT_ROOT / path).exists())
]

if len(missing_files) > 0:
    print("\nERROR: Missing image files:")
    print(missing_files[["path", "class", "split"]])
    raise FileNotFoundError(
        f"{len(missing_files)} image files are missing."
    )


# ============================================================
# Convert class names to integer labels
# ============================================================

class_to_index = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}

df["label"] = df["class"].map(class_to_index)


# ============================================================
# Dataset loader
# ============================================================

def load_image(path, label):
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


def create_dataset(split_name, shuffle=False):
    split_df = df[df["split"] == split_name].copy()

    paths = split_df["path"].values
    labels = split_df["label"].values

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(split_df),
            seed=RANDOM_SEED,
        )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


train_ds = create_dataset(
    "train",
    shuffle=True,
)

val_ds = create_dataset(
    "validation",
    shuffle=False,
)

test_ds = create_dataset(
    "test",
    shuffle=False,
)


print("\nDataset:")
print(f"  Training:   {len(df[df['split'] == 'train'])}")
print(f"  Validation: {len(df[df['split'] == 'validation'])}")
print(f"  Test:       {len(df[df['split'] == 'test'])}")


# ============================================================
# Build MobileNetV2
# ============================================================

print("\nBuilding MobileNetV2 transfer-learning model...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3),
    include_top=False,
    weights="imagenet",
)

# Freeze pretrained feature extractor
base_model.trainable = False


inputs = layers.Input(
    shape=(*IMAGE_SIZE, 3)
)

# MobileNetV2 expects pixels in the range [-1, 1].
x = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1,
)(inputs)

x = base_model(
    x,
    training=False,
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    len(CLASS_NAMES),
    activation="softmax",
)(x)


model = models.Model(
    inputs,
    outputs,
)


model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)


print("\nModel architecture:")

model.summary()


# ============================================================
# Train
# ============================================================

print("\nStarting training...")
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
# Save model and history
# ============================================================

model.save(
    MODEL_DIR / "mobilenetv2_transfer.keras"
)

history_df = pd.DataFrame(
    history.history
)

history_df.to_csv(
    RESULTS_DIR / "mobilenetv2_history.csv",
    index=False,
)


print("\nSaved:")
print("  models/mobilenetv2_transfer.keras")
print("  results/mobilenetv2_history.csv")


# ============================================================
# Training summary
# ============================================================

best_val_accuracy = max(
    history.history["val_accuracy"]
)

best_epoch = (
    np.argmax(
        history.history["val_accuracy"]
    )
    + 1
)


print("\n" + "=" * 60)
print("Training Complete")
print("=" * 60)

print(f"Training time: {training_time:.2f} seconds")
print(
    f"Best validation accuracy: "
    f"{best_val_accuracy:.4f}"
)
print(f"Best epoch: {best_epoch}")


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

    predicted_labels = np.argmax(
        predictions,
        axis=1,
    )

    y_true.extend(
        labels.numpy()
    )

    y_pred.extend(
        predicted_labels
    )


y_true = np.array(y_true)
y_pred = np.array(y_pred)


# ============================================================
# Classification report
# ============================================================

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0,
    output_dict=True,
)

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
)


report_df = pd.DataFrame(
    report
).transpose()


report_df.to_csv(
    RESULTS_DIR
    / "mobilenetv2_classification_report.csv"
)


# ============================================================
# Confusion matrix
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
)

print("Confusion Matrix:")
print(cm)


pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES,
).to_csv(
    RESULTS_DIR
    / "mobilenetv2_confusion_matrix.csv"
)


print("\nSaved:")
print(
    "  results/"
    "mobilenetv2_classification_report.csv"
)
print(
    "  results/"
    "mobilenetv2_confusion_matrix.csv"
)

print("\nTransfer learning experiment complete.")