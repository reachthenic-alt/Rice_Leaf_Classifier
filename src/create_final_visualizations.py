from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

COMPARISON_CSV = RESULTS_DIR / "final_model_comparison.csv"
VAL_HISTORY_CSV = RESULTS_DIR / "mobilenetv2_history.csv"
VAL_REPORT_CSV = RESULTS_DIR / "mobilenetv2_classification_report.csv"
TEST_REPORT_CSV = RESULTS_DIR / "final_test_classification_report.csv"
TEST_CM_CSV = RESULTS_DIR / "final_test_confusion_matrix.csv"

OUT_MODEL_COMP = RESULTS_DIR / "final_model_comparison.png"
OUT_TEST_CM = RESULTS_DIR / "final_test_confusion_matrix.png"
OUT_TEST_F1 = RESULTS_DIR / "final_test_per_class_f1.png"
OUT_VAL_VS_TEST = RESULTS_DIR / "final_validation_vs_test.png"

CLASS_NAMES = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy Leaf",
    "Tungro Virus",
]


# ============================================================
# 1. Final Model Comparison (Validation Performance Only)
# ============================================================

def plot_model_comparison():
    comp_df = pd.read_csv(COMPARISON_CSV)
    labels = [
        f"{row['model']} (SELECTED)" if row["status"] == "SELECTED" else row["model"]
        for _, row in comp_df.iterrows()
    ]
    x = np.arange(len(comp_df))
    width = 0.26

    best_acc = comp_df["best_validation_accuracy"].to_numpy() * 100.0
    final_acc = comp_df["final_validation_accuracy"].to_numpy() * 100.0
    macro_f1 = comp_df["macro_f1"].to_numpy() * 100.0

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width, best_acc, width, label="Best Val Accuracy", color="#2b8cbe")
    bars2 = ax.bar(x, final_acc, width, label="Final Val Accuracy (Epoch 15)", color="#7bccc4")
    bars3 = ax.bar(x + width, macro_f1, width, label="Validation Macro F1", color="#0868ac")

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylim(75, 92)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title(
        "Model Selection Comparison on Validation Set (n = 213)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9.5)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(OUT_MODEL_COMP, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 2. Final Test Confusion Matrix
# ============================================================

def plot_test_confusion_matrix():
    cm_df = pd.read_csv(TEST_CM_CSV, index_col=0)
    cm = cm_df.to_numpy()
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = cm / row_sums * 100.0

    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Image Count", fontsize=10)

    short_labels = ["Bacterial Leaf\nBlight", "Brown Spot", "Healthy Leaf", "Tungro Virus"]
    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))
    ax.set_xticklabels(short_labels, fontsize=9.5)
    ax.set_yticklabels(short_labels, fontsize=9.5)
    ax.set_xlabel("Predicted Class", fontsize=11, labelpad=8)
    ax.set_ylabel("True Class", fontsize=11, labelpad=8)
    ax.set_title(
        "Final Test Confusion Matrix — MobileNetV2 Transfer (n = 218)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "#111111"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=9.5,
                fontweight="bold" if i == j else "normal",
            )

    plt.tight_layout()
    plt.savefig(OUT_TEST_CM, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 3. Final Test Per-Class Metrics (Precision, Recall, F1)
# ============================================================

def plot_test_per_class_f1():
    report_df = pd.read_csv(TEST_REPORT_CSV, index_col=0)
    sub = report_df.loc[CLASS_NAMES]

    precision = sub["precision"].to_numpy() * 100.0
    recall = sub["recall"].to_numpy() * 100.0
    f1 = sub["f1-score"].to_numpy() * 100.0
    supports = sub["support"].astype(int).to_numpy()

    x = np.arange(len(CLASS_NAMES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 6))
    bars1 = ax.bar(x - width, precision, width, label="Precision", color="#74a9cf")
    bars2 = ax.bar(x, recall, width, label="Recall", color="#2b8cbe")
    bars3 = ax.bar(x + width, f1, width, label="F1-score", color="#045a8d")

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    x_labels = [f"{cls}\n(n = {n})" for cls, n in zip(CLASS_NAMES, supports)]
    ax.set_ylim(65, 104)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title(
        "Final Test Per-Class Performance — MobileNetV2 Transfer (n = 218)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9.5)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(OUT_TEST_F1, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 4. Validation vs Final Test Generalization
# ============================================================

def plot_validation_vs_test():
    history_df = pd.read_csv(VAL_HISTORY_CSV)
    val_report_df = pd.read_csv(VAL_REPORT_CSV, index_col=0)
    test_report_df = pd.read_csv(TEST_REPORT_CSV, index_col=0)

    best_val_acc = float(history_df["val_accuracy"].max()) * 100.0
    final_val_acc = float(val_report_df.loc["accuracy", "f1-score"]) * 100.0
    val_macro_f1 = float(val_report_df.loc["macro avg", "f1-score"]) * 100.0

    test_acc = float(test_report_df.loc["accuracy", "f1-score"]) * 100.0
    test_macro_f1 = float(test_report_df.loc["macro avg", "f1-score"]) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)

    # Panel 1: Accuracy
    acc_labels = ["Best Val\n(Epoch 14)", "Final Val\n(Epoch 15)", "Final Test\n(n = 218)"]
    acc_vals = [best_val_acc, final_val_acc, test_acc]
    acc_colors = ["#7bccc4", "#2b8cbe", "#08519c"]
    bars_acc = axes[0].bar(acc_labels, acc_vals, width=0.55, color=acc_colors)
    for bar in bars_acc:
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].set_title("Accuracy (Val vs Test)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Score (%)", fontsize=11)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].text(
        0.5,
        0.06,
        f"Test - Best Val: {test_acc - best_val_acc:+.2f} pp\n"
        f"Test - Final Val: {test_acc - final_val_acc:+.2f} pp",
        transform=axes[0].transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    # Panel 2: Macro F1
    f1_labels = ["Validation Macro F1\n(n = 213)", "Final Test Macro F1\n(n = 218)"]
    f1_vals = [val_macro_f1, test_macro_f1]
    f1_colors = ["#2b8cbe", "#08519c"]
    bars_f1 = axes[1].bar(f1_labels, f1_vals, width=0.45, color=f1_colors)
    for bar in bars_f1:
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[1].set_title("Macro F1 (Val vs Test)", fontsize=11.5, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].text(
        0.5,
        0.06,
        f"Test - Val Macro F1: {test_macro_f1 - val_macro_f1:+.2f} pp",
        transform=axes[1].transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    axes[0].set_ylim(78, 92)
    fig.suptitle(
        "Validation vs Held-Out Test Generalization — MobileNetV2 Transfer",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(OUT_VAL_VS_TEST, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    plot_model_comparison()
    plot_test_confusion_matrix()
    plot_test_per_class_f1()
    plot_validation_vs_test()
    print("Created final visualizations:")
    print(f"  {OUT_MODEL_COMP}")
    print(f"  {OUT_TEST_CM}")
    print(f"  {OUT_TEST_F1}")
    print(f"  {OUT_VAL_VS_TEST}")


if __name__ == "__main__":
    main()
