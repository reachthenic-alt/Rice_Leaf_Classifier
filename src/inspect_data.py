from pathlib import Path
from collections import defaultdict
import csv
import hashlib

from PIL import Image


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "Data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "Data" / "processed"

MANIFEST_FILE = PROCESSED_DIR / "manifest.csv"
CONFLICT_FILE = PROCESSED_DIR / "conflicts.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ============================================================
# Helper functions
# ============================================================

def get_image_files():
    """Return all supported image files inside class folders."""
    files = []

    for class_dir in sorted(DATA_DIR.iterdir()):
        if not class_dir.is_dir():
            continue

        for file in class_dir.rglob("*"):
            if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS:
                files.append(file)

    return sorted(files)


def get_file_hash(file_path):
    """Calculate SHA-256 hash of an image file."""
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def get_class_name(file_path):
    """Get the class name from the parent folder."""
    return file_path.parent.name


def choose_representative(files):
    """
    Choose one deterministic representative from a same-class
    duplicate group.

    Shorter filenames are preferred, which usually selects the
    original file instead of files such as '(1).jpg'.
    """
    return sorted(
        files,
        key=lambda path: (len(path.name), path.name.lower())
    )[0]


# ============================================================
# Main inspection
# ============================================================

print("=" * 60)
print("Rice Leaf Dataset Inspection")
print("=" * 60)

print(f"\nDataset: {DATA_DIR}")

image_files = get_image_files()

print(f"Total images found: {len(image_files)}")


# ============================================================
# Verify images and collect metadata
# ============================================================

records = []
hash_groups = defaultdict(list)

corrupt_count = 0

print("\nChecking images...")

for index, file_path in enumerate(image_files, start=1):

    relative_path = file_path.relative_to(PROJECT_ROOT)
    class_name = get_class_name(file_path)

    try:
        with Image.open(file_path) as image:
            image.verify()

        # Reopen because verify() invalidates the image object.
        with Image.open(file_path) as image:
            width, height = image.size
            mode = image.mode

        file_hash = get_file_hash(file_path)

        record = {
            "path": str(relative_path).replace("\\", "/"),
            "class": class_name,
            "width": width,
            "height": height,
            "mode": mode,
            "sha256": file_hash,
            "status": "keep",
        }

        records.append(record)
        hash_groups[file_hash].append(record)

    except Exception as error:
        corrupt_count += 1

        print(f"Corrupt: {relative_path}")
        print(f"  Error: {error}")


# ============================================================
# Classify duplicates and conflicts
# ============================================================

duplicate_count = 0
conflict_count = 0
duplicate_groups = 0
conflict_groups = 0

conflict_records = []

for file_hash, group in hash_groups.items():

    if len(group) == 1:
        # Normal image
        continue

    classes = set(record["class"] for record in group)

    # --------------------------------------------------------
    # Same image appears multiple times with the SAME label
    # --------------------------------------------------------
    if len(classes) == 1:

        duplicate_groups += 1

        # Convert records back to paths for representative selection
        group_paths = [
            PROJECT_ROOT / record["path"]
            for record in group
        ]

        representative_path = choose_representative(group_paths)

        representative_relative = str(
            representative_path.relative_to(PROJECT_ROOT)
        ).replace("\\", "/")

        for record in group:

            if record["path"] == representative_relative:
                record["status"] = "keep"
            else:
                record["status"] = "duplicate"
                duplicate_count += 1

    # --------------------------------------------------------
    # Same image appears under DIFFERENT labels
    # --------------------------------------------------------
    else:

        conflict_groups += 1

        for record in group:
            record["status"] = "conflict"
            conflict_count += 1
            conflict_records.append(record)


# ============================================================
# Save manifest.csv
# ============================================================

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

with open(MANIFEST_FILE, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "path",
            "class",
            "width",
            "height",
            "mode",
            "sha256",
            "status",
        ],
    )

    writer.writeheader()
    writer.writerows(records)


# ============================================================
# Save conflicts.csv
# ============================================================

with open(CONFLICT_FILE, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "path",
            "class",
            "width",
            "height",
            "mode",
            "sha256",
            "status",
        ],
    )

    writer.writeheader()
    writer.writerows(conflict_records)


# ============================================================
# Summary
# ============================================================

keep_count = sum(
    1 for record in records
    if record["status"] == "keep"
)

print("\n" + "=" * 60)
print("Dataset Summary")
print("=" * 60)

print(f"Total images:              {len(image_files)}")
print(f"Valid images:              {len(records)}")
print(f"Corrupt images:            {corrupt_count}")
print(f"Unique hashes:             {len(hash_groups)}")
print(f"Duplicate groups:          {duplicate_groups}")
print(f"Duplicate files excluded:  {duplicate_count}")
print(f"Conflict groups:           {conflict_groups}")
print(f"Conflict files excluded:   {conflict_count}")
print(f"Usable images:              {keep_count}")

print("\nClass distribution of usable images:")

class_counts = defaultdict(int)

for record in records:
    if record["status"] == "keep":
        class_counts[record["class"]] += 1

for class_name in sorted(class_counts):
    print(f"  {class_name}: {class_counts[class_name]}")

print("\nFiles created:")
print(f"  {MANIFEST_FILE}")
print(f"  {CONFLICT_FILE}")

print("\nRaw dataset was NOT modified.")