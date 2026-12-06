from pathlib import Path
import time

import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix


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
SEED = 42

CLASS_NAMES = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy Leaf",
    "Tungro Virus",
]

NUM_CLASSES = len(CLASS_NAMES)


# ============================================================
# Reproducibility
# ============================================================

tf.keras.utils.set_random_seed(SEED)


# ============================================================
# GPU check
# ============================================================

print("=" * 60)
print("Rice Leaf Disease - Baseline CNN")
print("=" * 60)

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("\nGPU detected:")
    for gpu in gpus:
        print(f"  {gpu}")
else:
    print("\nWARNING: No GPU detected.")


# ============================================================
# Load split information
# ============================================================

print("\nLoading split.csv...")

df = pd.read_csv(SPLIT_FILE)

# Actual split.csv columns:
# path, class, split

df["label"] = df["class"].map(
    {name: index for index, name in enumerate(CLASS_NAMES)}
)

if df["label"].isna().any():
    unknown_classes = df.loc[
        df["label"].isna(), "class"
    ].unique()

    raise ValueError(
        f"Unknown class(es) found: {unknown_classes}"
    )

df["label"] = df["label"].astype("int32")

# Convert relative paths into absolute paths.
df["path"] = df["path"].apply(
    lambda path: str(PROJECT_ROOT / path)
)

# Verify every image exists.
missing_files = df[~df["path"].apply(lambda path: Path(path).exists())]

if not missing_files.empty:
    print("\nERROR: Missing image files found:")
    print(missing_files.head())
    raise FileNotFoundError(
        f"{len(missing_files)} image files are missing."
    )

print(f"Total images: {len(df)}")


# ============================================================
# Create TensorFlow dataset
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

    image = tf.cast(
        image,
        tf.float32,
    ) / 255.0

    return image, label


def create_dataset(split_name, shuffle=False):
    split_df = df[df["split"] == split_name].copy()

    paths = split_df["path"].tolist()
    labels = split_df["label"].tolist()

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=SEED,
            reshuffle_each_iteration=True,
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


train_ds = create_dataset(
    "train",
    shuffle=True,
)

val_ds = create_dataset(
    "validation",
    shuffle=False,
)


# ============================================================
# Dataset summary
# ============================================================

train_count = len(
    df[df["split"] == "train"]
)

val_count = len(
    df[df["split"] == "validation"]
)

test_count = len(
    df[df["split"] == "test"]
)

print("\nDataset:")
print(f"  Training:   {train_count}")
print(f"  Validation: {val_count}")
print(f"  Test:       {test_count}")


# ============================================================
# Build baseline CNN
# ============================================================

print("\nBuilding baseline CNN...")

model = tf.keras.Sequential([
    tf.keras.layers.Input(
        shape=(224, 224, 3)
    ),

    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        padding="same",
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu",
        padding="same",
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        128,
        (3, 3),
        activation="relu",
        padding="same",
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128,
        activation="relu",
    ),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(
        NUM_CLASSES,
        activation="softmax",
    ),
])


# ============================================================
# Compile
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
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

# Save the trained model
model.save(MODEL_DIR / "baseline_cnn.keras")

# Save training history to a CSV file
history_df = pd.DataFrame(history.history)

history_df.to_csv(
    RESULTS_DIR / "baseline_history.csv",
    index=False,
)

print("\nSaved:")
print("  models/baseline_cnn.keras")
print("  results/baseline_history.csv")

# ============================================================
# Training results
# ============================================================

print("\n" + "=" * 60)
print("Training Complete")
print("=" * 60)

print(
    f"Training time: "
    f"{training_time:.2f} seconds"
)

best_val_accuracy = max(
    history.history["val_accuracy"]
)

print(
    f"Best validation accuracy: "
    f"{best_val_accuracy:.4f}"
)


# ============================================================
# Validation predictions
# ============================================================

print("\nCalculating validation metrics...")

y_true = []
y_pred = []

for images, labels in val_ds:

    predictions = model.predict(
        images,
        verbose=0,
    )

    predicted_labels = tf.argmax(
        predictions,
        axis=1,
    ).numpy()

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_labels)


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

report_df.to_csv(
    RESULTS_DIR / "baseline_classification_report.csv"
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
    RESULTS_DIR / "baseline_confusion_matrix.csv"
)