from pathlib import Path
import csv
import random
from collections import defaultdict


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_FILE = PROJECT_ROOT / "Data" / "processed" / "manifest.csv"
SPLIT_FILE = PROJECT_ROOT / "Data" / "processed" / "split.csv"


# ============================================================
# Settings
# ============================================================

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42


# ============================================================
# Load usable images
# ============================================================

print("=" * 60)
print("Rice Leaf Dataset Split")
print("=" * 60)

print(f"\nManifest: {MANIFEST_FILE}")

records = []

with open(MANIFEST_FILE, "r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["status"] == "keep":
            records.append(row)

print(f"Usable images: {len(records)}")


# ============================================================
# Group images by class
# ============================================================

class_groups = defaultdict(list)

for record in records:
    class_groups[record["class"]].append(record)


# ============================================================
# Stratified split
# ============================================================

random.seed(RANDOM_SEED)

split_records = []

for class_name in sorted(class_groups):

    images = class_groups[class_name]

    # Shuffle deterministically
    random.shuffle(images)

    total = len(images)

    train_count = int(total * TRAIN_RATIO)
    validation_count = int(total * VALIDATION_RATIO)

    # Remaining images go to test
    test_count = total - train_count - validation_count

    train_images = images[:train_count]

    validation_images = images[
        train_count:train_count + validation_count
    ]

    test_images = images[
        train_count + validation_count:
    ]

    for record in train_images:
        split_records.append({
            "path": record["path"],
            "class": record["class"],
            "split": "train",
        })

    for record in validation_images:
        split_records.append({
            "path": record["path"],
            "class": record["class"],
            "split": "validation",
        })

    for record in test_images:
        split_records.append({
            "path": record["path"],
            "class": record["class"],
            "split": "test",
        })

    print(f"\n{class_name}")
    print(f"  Total:       {total}")
    print(f"  Train:       {train_count}")
    print(f"  Validation:  {validation_count}")
    print(f"  Test:        {test_count}")


# ============================================================
# Save split.csv
# ============================================================

with open(SPLIT_FILE, "w", encoding="utf-8", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["path", "class", "split"],
    )

    writer.writeheader()
    writer.writerows(split_records)


# ============================================================
# Verify split totals
# ============================================================

split_counts = defaultdict(int)
class_split_counts = defaultdict(lambda: defaultdict(int))

for record in split_records:
    split_counts[record["split"]] += 1
    class_split_counts[
        record["class"]
    ][record["split"]] += 1


print("\n" + "=" * 60)
print("Final Split Summary")
print("=" * 60)

print(f"Train:       {split_counts['train']}")
print(f"Validation:  {split_counts['validation']}")
print(f"Test:        {split_counts['test']}")
print(f"Total:       {len(split_records)}")


print("\nClass distribution:")
print(
    f"{'Class':<25}"
    f"{'Train':>8}"
    f"{'Validation':>12}"
    f"{'Test':>8}"
)

print("-" * 53)

for class_name in sorted(class_split_counts):

    counts = class_split_counts[class_name]

    print(
        f"{class_name:<25}"
        f"{counts['train']:>8}"
        f"{counts['validation']:>12}"
        f"{counts['test']:>8}"
    )


# ============================================================
# Final checks
# ============================================================

expected_total = len(records)

actual_total = (
    split_counts["train"]
    + split_counts["validation"]
    + split_counts["test"]
)

if actual_total != expected_total:
    raise RuntimeError(
        "Split total does not match usable image count!"
    )

paths = [record["path"] for record in split_records]

if len(paths) != len(set(paths)):
    raise RuntimeError(
        "An image appears in more than one split!"
    )


print("\nChecks:")
print("  Total images preserved:    OK")
print("  No image in multiple sets: OK")
print("  Stratified by class:       OK")

print(f"\nCreated:")
print(f"  {SPLIT_FILE}")