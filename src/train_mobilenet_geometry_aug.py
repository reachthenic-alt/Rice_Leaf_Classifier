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
LEARNING_RATE = 0.001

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
print("Rice Leaf Disease - MobileNetV2 + Geometric Augmentation")
print("=" * 60)

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("\nGPU detected:")
    for gpu in gpus:
        print(f"  {gpu}")
else:
    print("\nWARNING: No GPU detected.")


# ============================================================
# Load split (train and validation only; test untouched)
# ============================================================

print("\nLoading split.csv (train + validation only)...")

df = pd.read_csv(SPLIT_FILE)

df = df[df["split"].isin(["train", "validation"])].copy().reset_index(drop=True)
df["rel_path"] = df["path"]
df["abs_path"] = df["rel_path"].apply(lambda path: str(PROJECT_ROOT / path))

missing_files = df[
    ~df["abs_path"].apply(lambda path: Path(path).exists())
]

if len(missing_files) > 0:
    print("\nERROR: Missing image files:")
    print(missing_files[["rel_path", "class", "split"]])
    raise FileNotFoundError(
        f"{len(missing_files)} image files are missing."
    )

class_to_index = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}

df["label"] = df["class"].map(class_to_index)


# ============================================================
# Dataset loader (matches src/train_mobilenet.py preprocessing)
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
    split_df = df[df["split"] == split_name].copy().reset_index(drop=True)

    paths = split_df["abs_path"].values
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

    return dataset, split_df


train_ds, train_df = create_dataset(
    "train",
    shuffle=True,
)

val_ds, val_df = create_dataset(
    "validation",
    shuffle=False,
)

print("\nDataset (test set untouched and not loaded):")
print(f"  Training:   {len(train_df)}")
print(f"  Validation: {len(val_df)}")


# ============================================================
# Conservative geometric augmentation (training only)
# ============================================================

data_augmentation = models.Sequential(
    [
        layers.RandomFlip(
            mode="horizontal",
            seed=RANDOM_SEED,
        ),
        layers.RandomRotation(
            factor=0.05,
            fill_mode="reflect",
            interpolation="bilinear",
            seed=RANDOM_SEED,
        ),
        layers.RandomZoom(
            height_factor=(-0.10, 0.10),
            width_factor=None,
            fill_mode="reflect",
            interpolation="bilinear",
            seed=RANDOM_SEED,
        ),
    ],
    name="geometric_augmentation",
)

# Verify augmentation is an exact identity when training=False (validation)
sample_images, _ = next(iter(val_ds))
val_aug_diff = float(
    tf.reduce_max(tf.abs(data_augmentation(sample_images, training=False) - sample_images))
)
if val_aug_diff != 0.0:
    raise RuntimeError(f"Validation augmentation non-zero diff: {val_aug_diff}")
print("\nVerified: geometric augmentation is identity when training=False.")


# ============================================================
# Build MobileNetV2 (same frozen architecture as train_mobilenet.py)
# ============================================================

print("\nBuilding MobileNetV2 transfer-learning model with geometric augmentation...")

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

# Pipeline: resize 224x224 -> geometric augmentation (train only) -> normalize [-1, 1]
x = data_augmentation(inputs)

x = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1,
)(x)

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
        learning_rate=LEARNING_RATE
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

model_out = MODEL_DIR / "mobilenetv2_geometry_aug.keras"
history_out = RESULTS_DIR / "mobilenetv2_geometry_aug_history.csv"

model.save(model_out)

history_df = pd.DataFrame(history.history)
history_df.to_csv(history_out, index=False)

print("\nSaved:")
print(f"  {model_out}")
print(f"  {history_out}")


# ============================================================
# Training summary
# ============================================================

best_val_accuracy = max(history.history["val_accuracy"])
final_val_accuracy = history.history["val_accuracy"][-1]
best_epoch = int(np.argmax(history.history["val_accuracy"]) + 1)

print("\n" + "=" * 60)
print("Training Complete")
print("=" * 60)
print(f"Training time:            {training_time:.2f} seconds")
print(f"Best validation accuracy: {best_val_accuracy:.4f} (epoch {best_epoch})")
print(f"Final validation acc:     {final_val_accuracy:.4f} (epoch {EPOCHS})")


# ============================================================
# Validation evaluation
# ============================================================

print("\nCalculating validation metrics...")

probabilities = model.predict(
    val_ds,
    verbose=0,
)
y_pred = np.argmax(probabilities, axis=1)
confidence = np.max(probabilities, axis=1)
y_true = val_df["label"].to_numpy()

# Confirm exact alignment with val_ds labels
val_ds_labels = np.concatenate([labels.numpy() for _, labels in val_ds], axis=0)
if not np.array_equal(y_true, val_ds_labels):
    raise RuntimeError("Validation dataset label alignment mismatch!")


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

report_df = pd.DataFrame(report).transpose()
report_out = RESULTS_DIR / "mobilenetv2_geometry_aug_classification_report.csv"
report_df.to_csv(report_out)


# ============================================================
# Confusion matrix
# ============================================================

cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASS_NAMES)))

print("Confusion Matrix:")
print(cm)

cm_out = RESULTS_DIR / "mobilenetv2_geometry_aug_confusion_matrix.csv"
pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES,
).to_csv(cm_out)


# ============================================================
# Validation predictions table
# ============================================================

preds_df = pd.DataFrame({
    "path": val_df["rel_path"],
    "true_class": val_df["class"],
    "true_label": y_true,
    "predicted_label": y_pred,
    "predicted_class": [CLASS_NAMES[idx] for idx in y_pred],
    "confidence": confidence,
    "correct": y_true == y_pred,
})

preds_out = RESULTS_DIR / "mobilenetv2_geometry_aug_validation_predictions.csv"
preds_df.to_csv(preds_out, index=False)

blb_idx = CLASS_NAMES.index("Bacterial Leaf Blight")
tungro_idx = CLASS_NAMES.index("Tungro Virus")
tungro_to_blb = int(cm[tungro_idx, blb_idx])
blb_to_tungro = int(cm[blb_idx, tungro_idx])

print("\nBLB / Tungro Confusion Summary:")
print(f"  Tungro -> BLB errors:       {tungro_to_blb}")
print(f"  BLB -> Tungro errors:       {blb_to_tungro}")
print(f"  Total BLB/Tungro confusion: {tungro_to_blb + blb_to_tungro}")

print("\nSaved:")
print(f"  {report_out}")
print(f"  {cm_out}")
print(f"  {preds_out}")

print("\nGeometric augmentation experiment complete.")
