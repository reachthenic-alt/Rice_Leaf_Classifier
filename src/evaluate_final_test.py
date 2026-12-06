from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLIT_FILE = PROJECT_ROOT / "Data" / "processed" / "split.csv"
MODEL_FILE = PROJECT_ROOT / "models" / "mobilenetv2_transfer.keras"
RESULTS_DIR = PROJECT_ROOT / "results"

CHAMPION_VAL_REPORT_FILE = RESULTS_DIR / "mobilenetv2_classification_report.csv"
CHAMPION_VAL_CM_FILE = RESULTS_DIR / "mobilenetv2_confusion_matrix.csv"
CHAMPION_HISTORY_FILE = RESULTS_DIR / "mobilenetv2_history.csv"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

CLASS_NAMES = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy Leaf",
    "Tungro Virus",
]

EXPECTED_TEST_COUNTS = {
    "Bacterial Leaf Blight": 51,
    "Brown Spot": 53,
    "Healthy Leaf": 39,
    "Tungro Virus": 75,
}


# ============================================================
# Dataset loader (exact match to src/train_mobilenet.py)
# ============================================================

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False,
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32)
    return image, label


def create_dataset(split_df):
    paths = split_df["abs_path"].values
    labels = split_df["label"].values
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def main():
    print("=" * 64)
    print("Rice Leaf Classifier - Final Model Test Evaluation")
    print("=" * 64)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Champion model not found: {MODEL_FILE}")

    split_df = pd.read_csv(SPLIT_FILE)
    class_to_index = {name: idx for idx, name in enumerate(CLASS_NAMES)}

    split_df["rel_path"] = split_df["path"]
    split_df["abs_path"] = split_df["rel_path"].apply(lambda p: str(PROJECT_ROOT / p))
    split_df["label"] = split_df["class"].map(class_to_index)

    val_df = split_df[split_df["split"] == "validation"].copy().reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].copy().reset_index(drop=True)

    # Step 1: Verify test split counts
    if len(test_df) != 218:
        raise RuntimeError(f"Expected 218 test images, found {len(test_df)}")
    actual_test_counts = test_df["class"].value_counts().to_dict()
    if actual_test_counts != EXPECTED_TEST_COUNTS:
        raise RuntimeError(
            f"Test class counts mismatch: expected {EXPECTED_TEST_COUNTS}, got {actual_test_counts}"
        )

    print("\nTest split verified (218 images):")
    for cls in CLASS_NAMES:
        print(f"  {cls:<24}: {actual_test_counts[cls]}")

    # Check all test files exist
    missing = test_df[~test_df["abs_path"].apply(lambda p: Path(p).exists())]
    if len(missing) > 0:
        raise FileNotFoundError(f"{len(missing)} test images missing")

    print(f"\nLoading final champion model:\n  {MODEL_FILE}")
    model = tf.keras.models.load_model(MODEL_FILE)

    # Verify model reproduces recorded champion validation confusion matrix
    val_ds = create_dataset(val_df)
    val_probs = model.predict(val_ds, verbose=0)
    val_pred = np.argmax(val_probs, axis=1)
    val_true = val_df["label"].to_numpy()
    val_cm = confusion_matrix(val_true, val_pred, labels=range(len(CLASS_NAMES)))
    recorded_val_cm = pd.read_csv(CHAMPION_VAL_CM_FILE, index_col=0).to_numpy()
    if not np.array_equal(val_cm, recorded_val_cm):
        raise RuntimeError(
            f"Validation confusion matrix mismatch!\nComputed:\n{val_cm}\nRecorded:\n{recorded_val_cm}"
        )
    print("Verified: champion model exactly reproduces recorded validation confusion matrix.")

    # Step 2: Final Test Evaluation
    print("\nEvaluating champion model on untouched TEST split...")
    test_ds = create_dataset(test_df)
    test_ds_labels = np.concatenate([labels.numpy() for _, labels in test_ds], axis=0)
    test_true = test_df["label"].to_numpy()
    if not np.array_equal(test_true, test_ds_labels):
        raise RuntimeError("Test dataset label alignment mismatch!")

    test_probs = model.predict(test_ds, verbose=0)
    test_pred = np.argmax(test_probs, axis=1)
    test_conf = np.max(test_probs, axis=1)

    # Step 3: Save final test results
    report = classification_report(
        test_true,
        test_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    report_df = pd.DataFrame(report).transpose()
    report_out = RESULTS_DIR / "final_test_classification_report.csv"
    report_df.to_csv(report_out)

    cm = confusion_matrix(test_true, test_pred, labels=range(len(CLASS_NAMES)))
    cm_out = RESULTS_DIR / "final_test_confusion_matrix.csv"
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(cm_out)

    preds_df = pd.DataFrame({
        "path": test_df["rel_path"],
        "true_class": test_df["class"],
        "true_label": test_true,
        "predicted_label": test_pred,
        "predicted_class": [CLASS_NAMES[i] for i in test_pred],
        "confidence": test_conf,
        "correct": test_true == test_pred,
    })
    preds_out = RESULTS_DIR / "final_test_predictions.csv"
    preds_df.to_csv(preds_out, index=False)

    errors_df = (
        preds_df[~preds_df["correct"]][["path", "true_class", "predicted_class", "confidence"]]
        .sort_values("confidence", ascending=False)
        .reset_index(drop=True)
    )
    errors_out = RESULTS_DIR / "final_test_error_analysis.csv"
    errors_df.to_csv(errors_out, index=False)

    print("\n" + "=" * 64)
    print("Final Test Classification Report")
    print("=" * 64)
    print(
        classification_report(
            test_true,
            test_pred,
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        )
    )

    print("Final Test Confusion Matrix (rows=true, cols=predicted):")
    print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())

    blb_idx = CLASS_NAMES.index("Bacterial Leaf Blight")
    tungro_idx = CLASS_NAMES.index("Tungro Virus")
    blb_to_tungro = int(cm[blb_idx, tungro_idx])
    tungro_to_blb = int(cm[tungro_idx, blb_idx])

    print("\nTest BLB / Tungro Confusion:")
    print(f"  BLB -> Tungro errors:       {blb_to_tungro}")
    print(f"  Tungro -> BLB errors:       {tungro_to_blb}")
    print(f"  Total BLB/Tungro confusion: {blb_to_tungro + tungro_to_blb}")

    print("\nAll Test Misclassification Pairs:")
    error_pairs = (
        errors_df.groupby(["true_class", "predicted_class"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    print(error_pairs.to_string(index=False))

    # Generalization comparison against champion validation
    history_df = pd.read_csv(CHAMPION_HISTORY_FILE)
    val_report_df = pd.read_csv(CHAMPION_VAL_REPORT_FILE, index_col=0)

    best_val_acc = float(history_df["val_accuracy"].max())
    final_val_acc = float(val_report_df.loc["accuracy", "f1-score"])
    val_macro_f1 = float(val_report_df.loc["macro avg", "f1-score"])

    test_acc = float(report["accuracy"])
    test_macro_f1 = float(report["macro avg"]["f1-score"])

    print("\n" + "=" * 64)
    print("Generalization Comparison (Validation vs Final Test)")
    print("=" * 64)
    print(f"Best validation accuracy : {best_val_acc:.4f}")
    print(f"Final validation accuracy: {final_val_acc:.4f}")
    print(f"Test accuracy            : {test_acc:.4f}")
    print(f"Test - Best Val Acc      : {test_acc - best_val_acc:+.4f}")
    print(f"Test - Final Val Acc     : {test_acc - final_val_acc:+.4f}")
    print(f"Validation Macro F1      : {val_macro_f1:.4f}")
    print(f"Test Macro F1            : {test_macro_f1:.4f}")
    print(f"Test - Val Macro F1      : {test_macro_f1 - val_macro_f1:+.4f}")

    print("\nSaved final test artifacts:")
    print(f"  {report_out}")
    print(f"  {cm_out}")
    print(f"  {preds_out}")
    print(f"  {errors_out}")


if __name__ == "__main__":
    main()
