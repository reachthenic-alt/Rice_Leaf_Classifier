from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ERROR_FILE = (
    PROJECT_ROOT
    / "results"
    / "validation_misclassifications.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "validation_error_analysis.png"
)


# ============================================================
# Load errors
# ============================================================

errors = pd.read_csv(ERROR_FILE)

# Focus on the most important confusion:
# BLB <-> Tungro

target_classes = {
    "Bacterial Leaf Blight",
    "Tungro Virus",
}

focused_errors = errors[
    errors["true_class"].isin(target_classes)
    & errors["predicted_class"].isin(target_classes)
].copy()

# Highest-confidence mistakes first
focused_errors = focused_errors.sort_values(
    "confidence",
    ascending=False
)

print("=" * 60)
print("Visual Error Analysis")
print("=" * 60)

print(
    f"BLB <-> Tungro errors: "
    f"{len(focused_errors)}"
)

print("\nErrors being displayed:")

print(
    focused_errors[
        [
            "true_class",
            "predicted_class",
            "confidence",
            "path"
        ]
    ].to_string(index=False)
)


# ============================================================
# Create grid
# ============================================================

n_images = len(focused_errors)

columns = 4
rows = (n_images + columns - 1) // columns

fig, axes = plt.subplots(
    rows,
    columns,
    figsize=(16, rows * 4)
)

# Make axes always iterable
axes = axes.flatten()


# ============================================================
# Plot images
# ============================================================

for ax, (_, row) in zip(
    axes,
    focused_errors.iterrows()
):

    image_path = Path(row["path"])

    # Paths in split.csv are relative to project root
    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path

    image = Image.open(image_path).convert("RGB")

    ax.imshow(image)

    true_class = row["true_class"]
    predicted_class = row["predicted_class"]
    confidence = row["confidence"]

    ax.set_title(
        f"True: {true_class}\n"
        f"Pred: {predicted_class}\n"
        f"Confidence: {confidence:.2%}"
    )

    ax.axis("off")


# Hide unused axes
for ax in axes[n_images:]:
    ax.axis("off")


plt.tight_layout()

plt.savefig(
    OUTPUT_FILE,
    dpi=150,
    bbox_inches="tight"
)

plt.close()


print(
    f"\nSaved visualization to:\n"
    f"{OUTPUT_FILE}"
)