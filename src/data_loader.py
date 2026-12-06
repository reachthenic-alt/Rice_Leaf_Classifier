from pathlib import Path
import csv

import tensorflow as tf


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLIT_FILE = PROJECT_ROOT / "Data" / "processed" / "split.csv"


# ============================================================
# Settings
# ============================================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

CLASS_NAMES = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy Leaf",
    "Tungro Virus",
]

CLASS_TO_INDEX = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}


# ============================================================
# Load split.csv
# ============================================================

def load_split_records(split_name):

    records = []

    with open(SPLIT_FILE, "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row["split"] == split_name:
                records.append(row)

    return records


# ============================================================
# Image loading function
# ============================================================

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False,
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE,
    )

    image = tf.cast(image, tf.float32) / 255.0

    return image, label


# ============================================================
# Create TensorFlow dataset
# ============================================================

def create_dataset(split_name):

    records = load_split_records(split_name)

    paths = [
        str(PROJECT_ROOT / record["path"])
        for record in records
    ]

    labels = [
        CLASS_TO_INDEX[record["class"]]
        for record in records
    ]

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset, records


# ============================================================
# Smoke test
# ============================================================

print("=" * 60)
print("Rice Leaf Data Loading Smoke Test")
print("=" * 60)

print(f"\nImage size: {IMAGE_SIZE}")
print(f"Batch size: {BATCH_SIZE}")

print("\nLoading datasets...")

train_dataset, train_records = create_dataset("train")
validation_dataset, validation_records = create_dataset("validation")
test_dataset, test_records = create_dataset("test")


# ============================================================
# Check dataset sizes
# ============================================================

print("\nDataset sizes:")
print(f"  Train:       {len(train_records)}")
print(f"  Validation:  {len(validation_records)}")
print(f"  Test:        {len(test_records)}")


# ============================================================
# Inspect one batch
# ============================================================

print("\nChecking first training batch...")

images, labels = next(iter(train_dataset))

print(f"  Image tensor shape: {images.shape}")
print(f"  Label tensor shape: {labels.shape}")
print(f"  Image data type:    {images.dtype}")
print(f"  Label data type:    {labels.dtype}")

print(
    f"  Pixel range:        "
    f"{tf.reduce_min(images).numpy():.3f} - "
    f"{tf.reduce_max(images).numpy():.3f}"
)


# ============================================================
# Check labels
# ============================================================

print("\nSample labels:")

for label in labels[:10].numpy():

    print(
        f"  {label} → {CLASS_NAMES[label]}"
    )


# ============================================================
# Final checks
# ============================================================

assert images.shape[1:] == (
    IMAGE_SIZE[0],
    IMAGE_SIZE[1],
    3,
)

assert images.dtype == tf.float32

assert tf.reduce_min(images).numpy() >= 0.0
assert tf.reduce_max(images).numpy() <= 1.0

assert len(train_records) == 998
assert len(validation_records) == 213
assert len(test_records) == 218


print("\n" + "=" * 60)
print("SMOKE TEST PASSED")
print("=" * 60)

print("\nThe pipeline can successfully:")
print("  ✓ Read split.csv")
print("  ✓ Locate images")
print("  ✓ Decode images")
print("  ✓ Resize images to 224x224")
print("  ✓ Convert pixels to float32")
print("  ✓ Normalize pixels to 0-1")
print("  ✓ Convert class names to numeric labels")
print("  ✓ Create TensorFlow datasets")