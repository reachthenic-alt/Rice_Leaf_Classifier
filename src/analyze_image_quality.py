from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_FILE = PROJECT_ROOT / "Data" / "processed" / "manifest.csv"
SPLIT_FILE = PROJECT_ROOT / "Data" / "processed" / "split.csv"
VAL_PREDICTIONS_FILE = PROJECT_ROOT / "results" / "validation_predictions.csv"
VAL_MISCLASS_FILE = PROJECT_ROOT / "results" / "validation_misclassifications.csv"

RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_CSV = RESULTS_DIR / "image_quality_analysis.csv"
PLOT_CLASS_FILE = RESULTS_DIR / "image_quality_class_distributions.png"
PLOT_VAL_FILE = RESULTS_DIR / "image_quality_validation_correct_vs_incorrect.png"
PLOT_BLB_TUNGRO_FILE = RESULTS_DIR / "image_quality_blb_tungro_comparison.png"

CLASS_NAMES = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Healthy Leaf",
    "Tungro Virus",
]

SHORT_CLASS_NAMES = {
    "Bacterial Leaf Blight": "BLB",
    "Brown Spot": "Brown Spot",
    "Healthy Leaf": "Healthy",
    "Tungro Virus": "Tungro",
}

METRICS = [
    ("resolution", "Resolution (pixels)", True),
    ("aspect_ratio", "Aspect Ratio (width / height)", False),
    ("brightness", "Brightness (mean grayscale 0-255)", False),
    ("contrast", "Contrast (std grayscale 0-255)", False),
]


# ============================================================
# Statistical helpers
# ============================================================

def cliffs_delta(x, y):
    """Compute Cliff's delta effect size for two 1D arrays (x relative to y)."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(x_arr) == 0 or len(y_arr) == 0:
        return np.nan
    diff = x_arr[:, None] - y_arr[None, :]
    greater = np.sum(diff > 0)
    less = np.sum(diff < 0)
    return float((greater - less) / (len(x_arr) * len(y_arr)))


def cohens_d(x, y):
    """Compute pooled-SD Cohen's d effect size (x minus y)."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n1, n2 = len(x_arr), len(y_arr)
    if n1 < 2 or n2 < 2:
        return np.nan
    var1 = np.var(x_arr, ddof=1)
    var2 = np.var(y_arr, ddof=1)
    pooled_sd = math.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_sd == 0:
        return 0.0
    return float((np.mean(x_arr) - np.mean(y_arr)) / pooled_sd)


def mann_whitney_u_pvalue(x, y):
    """
    Compute two-sided Mann-Whitney U statistic and normal-approximation
    p-value with tie correction.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n1, n2 = len(x_arr), len(y_arr)
    if n1 == 0 or n2 == 0:
        return np.nan, np.nan

    combined = np.concatenate([x_arr, y_arr])
    ranks = pd.Series(combined).rank(method="average").to_numpy()
    r1 = np.sum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u_stat = min(u1, u2)

    n = n1 + n2
    _, counts = np.unique(combined, return_counts=True)
    tie_term = np.sum(counts ** 3 - counts) / (n * (n - 1)) if n > 1 else 0.0
    std_u = math.sqrt((n1 * n2 / 12.0) * ((n + 1) - tie_term))
    if std_u == 0:
        return float(u_stat), 1.0

    z = (abs(u1 - n1 * n2 / 2.0) - 0.5) / std_u
    z = max(z, 0.0)
    p_value = math.erfc(z / math.sqrt(2.0))
    return float(u_stat), float(p_value)


def summarize_group(df, group_col, group_order, metrics):
    """Return a DataFrame of descriptive statistics per group and metric."""
    rows = []
    for group in group_order:
        sub = df[df[group_col] == group]
        for metric, _, _ in metrics:
            vals = sub[metric].to_numpy(dtype=np.float64)
            rows.append({
                "group": group,
                "metric": metric,
                "n": len(vals),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "median": float(np.median(vals)),
                "q25": float(np.percentile(vals, 25)),
                "q75": float(np.percentile(vals, 75)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            })
    return pd.DataFrame(rows)


def compare_two_groups(df_a, df_b, label_a, label_b, metrics):
    """Compute descriptive differences, effect sizes, and Mann-Whitney U."""
    rows = []
    for metric, _, _ in metrics:
        a = df_a[metric].to_numpy(dtype=np.float64)
        b = df_b[metric].to_numpy(dtype=np.float64)
        _, p_val = mann_whitney_u_pvalue(a, b)
        rows.append({
            "comparison": f"{label_a} vs {label_b}",
            "metric": metric,
            "n_a": len(a),
            "n_b": len(b),
            "mean_a": float(np.mean(a)),
            "mean_b": float(np.mean(b)),
            "median_a": float(np.median(a)),
            "median_b": float(np.median(b)),
            "cohens_d": cohens_d(a, b),
            "cliffs_delta": cliffs_delta(a, b),
            "mwu_p": p_val,
        })
    return pd.DataFrame(rows)


def print_summary_table(summary_df, title):
    """Print formatted summary statistics grouped by metric."""
    print(f"\n{'=' * 78}")
    print(title)
    print(f"{'=' * 78}")
    for metric, label, _ in METRICS:
        sub = summary_df[summary_df["metric"] == metric]
        print(f"\nMetric: {label}")
        print(
            f"{'Group':<26} {'N':>5} {'Mean':>12} {'Std':>12} "
            f"{'Median':>12} {'IQR':>18} {'Range':>22}"
        )
        print("-" * 112)
        for _, row in sub.iterrows():
            iqr_str = f"[{row['q25']:.2f}, {row['q75']:.2f}]"
            rng_str = f"[{row['min']:.2f}, {row['max']:.2f}]"
            if metric == "resolution":
                iqr_str = f"[{row['q25']:.0f}, {row['q75']:.0f}]"
                rng_str = f"[{row['min']:.0f}, {row['max']:.0f}]"
                print(
                    f"{row['group']:<26} {int(row['n']):>5} "
                    f"{row['mean']:>12.1f} {row['std']:>12.1f} "
                    f"{row['median']:>12.1f} {iqr_str:>18} {rng_str:>22}"
                )
            else:
                print(
                    f"{row['group']:<26} {int(row['n']):>5} "
                    f"{row['mean']:>12.3f} {row['std']:>12.3f} "
                    f"{row['median']:>12.3f} {iqr_str:>18} {rng_str:>22}"
                )


def print_comparison_table(comp_df, title):
    """Print formatted two-group comparison results."""
    print(f"\n{'=' * 78}")
    print(title)
    print(f"{'=' * 78}")
    print(
        f"{'Metric':<14} {'N_A':>4} {'N_B':>4} {'Mean_A':>11} {'Mean_B':>11} "
        f"{'Med_A':>11} {'Med_B':>11} {'Cohen_d':>9} {'Cliff_d':>9} {'MWU_p':>10}"
    )
    print("-" * 102)
    for _, row in comp_df.iterrows():
        if row["metric"] == "resolution":
            print(
                f"{row['metric']:<14} {int(row['n_a']):>4} {int(row['n_b']):>4} "
                f"{row['mean_a']:>11.1f} {row['mean_b']:>11.1f} "
                f"{row['median_a']:>11.1f} {row['median_b']:>11.1f} "
                f"{row['cohens_d']:>9.3f} {row['cliffs_delta']:>9.3f} "
                f"{row['mwu_p']:>10.4g}"
            )
        else:
            print(
                f"{row['metric']:<14} {int(row['n_a']):>4} {int(row['n_b']):>4} "
                f"{row['mean_a']:>11.3f} {row['mean_b']:>11.3f} "
                f"{row['median_a']:>11.3f} {row['median_b']:>11.3f} "
                f"{row['cohens_d']:>9.3f} {row['cliffs_delta']:>9.3f} "
                f"{row['mwu_p']:>10.4g}"
            )


# ============================================================
# Plotting helpers
# ============================================================

def plot_grouped_metrics(
    df,
    group_col,
    group_order,
    group_labels,
    colors,
    title,
    output_path,
    show_points=True,
    point_alpha=0.35,
):
    """Create a 2x2 boxplot + scatter figure for the four quality metrics."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    rng = np.random.default_rng(42)

    for ax, (metric, ylabel, use_log) in zip(axes, METRICS):
        data = [
            df.loc[df[group_col] == grp, metric].to_numpy(dtype=np.float64)
            for grp in group_order
        ]

        bp = ax.boxplot(
            data,
            positions=range(1, len(group_order) + 1),
            widths=0.5,
            patch_artist=True,
            showfliers=not show_points,
            medianprops={"color": "#111111", "linewidth": 2.0},
            whiskerprops={"color": "#444444", "linewidth": 1.2},
            capprops={"color": "#444444", "linewidth": 1.2},
        )

        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
            patch.set_edgecolor("#333333")
            patch.set_linewidth(1.1)

        if show_points:
            for idx, (vals, color) in enumerate(zip(data, colors), start=1):
                jitter = rng.uniform(-0.16, 0.16, size=len(vals))
                ax.scatter(
                    np.full_like(vals, idx, dtype=np.float64) + jitter,
                    vals,
                    color=color,
                    edgecolor="#222222",
                    linewidth=0.3,
                    s=24 if len(vals) <= 70 else 10,
                    alpha=point_alpha if len(vals) > 20 else 0.8,
                    zorder=3,
                )

        if use_log:
            ax.set_yscale("log")

        ax.set_xticks(range(1, len(group_order) + 1))
        ax.set_xticklabels(group_labels, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(ylabel.split(" (")[0], fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Step 1 & 2: Compute quality metrics for all usable images
# ============================================================

def compute_image_quality_table():
    """Load split.csv and manifest.csv and measure image quality for all usable images."""
    split_df = pd.read_csv(SPLIT_FILE)
    manifest_df = pd.read_csv(MANIFEST_FILE)
    manifest_keep = manifest_df[manifest_df["status"] == "keep"].copy()

    if len(split_df) != len(manifest_keep):
        raise RuntimeError(
            f"Row count mismatch: split.csv={len(split_df)}, "
            f"manifest keep={len(manifest_keep)}"
        )

    merged = split_df.merge(
        manifest_keep[["path", "class", "width", "height", "sha256"]],
        on=["path", "class"],
        how="left",
        validate="one_to_one",
    )
    if merged["sha256"].isna().any():
        raise RuntimeError("Some split.csv records could not be matched to manifest.csv")

    records = []
    for _, row in merged.iterrows():
        rel_path = row["path"]
        img_path = PROJECT_ROOT / rel_path
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        with Image.open(img_path) as img:
            width, height = img.size
            if width != int(row["width"]) or height != int(row["height"]):
                raise RuntimeError(
                    f"Dimension mismatch for {rel_path}: "
                    f"PIL=({width},{height}) vs manifest=({row['width']},{row['height']})"
                )
            rgb_img = img.convert("RGB")
            gray_arr = np.asarray(rgb_img.convert("L"), dtype=np.float32)

        aspect_ratio = float(width) / float(height)
        resolution = int(width) * int(height)
        brightness = float(np.mean(gray_arr))
        contrast = float(np.std(gray_arr))

        records.append({
            "path": rel_path,
            "sha256": row["sha256"],
            "class": row["class"],
            "split": row["split"],
            "width": int(width),
            "height": int(height),
            "aspect_ratio": round(aspect_ratio, 6),
            "resolution": resolution,
            "brightness": round(brightness, 4),
            "contrast": round(contrast, 4),
        })

    return pd.DataFrame(records)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Rice Leaf Classifier - Dataset & Image-Quality Analysis")
    print("=" * 78)

    quality_df = compute_image_quality_table()
    quality_df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nUsable images analyzed: {len(quality_df)}")
    print("Split breakdown:")
    print(quality_df["split"].value_counts().reindex(["train", "validation", "test"]).to_string())
    print(f"\nSaved raw measurements to:\n  {OUTPUT_CSV}")

    # ============================================================
    # Class-level analysis (Train + Validation only; test excluded)
    # ============================================================
    dev_df = quality_df[quality_df["split"].isin(["train", "validation"])].copy()
    print(
        f"\nNote: Class-level analysis uses Train + Validation only "
        f"(n={len(dev_df)}; Test split n={(quality_df['split'] == 'test').sum()} excluded "
        f"from modeling/augmentation decisions)."
    )

    class_summary = summarize_group(dev_df, "class", CLASS_NAMES, METRICS)
    print_summary_table(
        class_summary,
        "Class-Level Image Quality Summary (Train + Validation, n=1,211)",
    )

    print("\nTop common (width x height) dimensions per class (Train + Validation):")
    for cls in CLASS_NAMES:
        sub = dev_df[dev_df["class"] == cls]
        dims = (sub["width"].astype(str) + "x" + sub["height"].astype(str)).value_counts().head(5)
        dim_str = ", ".join(f"{k} ({v})" for k, v in dims.items())
        print(f"  {cls:<24}: {dim_str}")

    blb_dev = dev_df[dev_df["class"] == "Bacterial Leaf Blight"]
    tungro_dev = dev_df[dev_df["class"] == "Tungro Virus"]
    blb_vs_tungro_class = compare_two_groups(
        blb_dev, tungro_dev, "BLB", "Tungro", METRICS
    )
    print_comparison_table(
        blb_vs_tungro_class,
        "Class-Level Comparison: Bacterial Leaf Blight vs Tungro Virus (Train + Val)",
    )

    class_labels = [
        f"{SHORT_CLASS_NAMES[c]}\n(n={(dev_df['class'] == c).sum()})"
        for c in CLASS_NAMES
    ]
    plot_grouped_metrics(
        dev_df,
        group_col="class",
        group_order=CLASS_NAMES,
        group_labels=class_labels,
        colors=["#d95f02", "#7570b3", "#1b9e77", "#e7298a"],
        title="Class-Level Image Quality Distributions (Train + Validation, n=1,211)",
        output_path=PLOT_CLASS_FILE,
        show_points=True,
        point_alpha=0.22,
    )
    print(f"\nSaved class-level plot:\n  {PLOT_CLASS_FILE}")

    # ============================================================
    # Validation Correct vs Incorrect Analysis
    # ============================================================
    val_preds = pd.read_csv(VAL_PREDICTIONS_FILE)
    val_misclass = pd.read_csv(VAL_MISCLASS_FILE)
    val_quality = quality_df[quality_df["split"] == "validation"].copy()

    val_merged = val_preds.merge(
        val_quality,
        on="path",
        how="inner",
        validate="one_to_one",
    )
    if len(val_merged) != len(val_preds):
        raise RuntimeError(
            f"Validation merge mismatch: merged={len(val_merged)} vs preds={len(val_preds)}"
        )

    n_incorrect = int((~val_merged["correct"]).sum())
    if n_incorrect != len(val_misclass):
        raise RuntimeError(
            f"Incorrect count mismatch: {n_incorrect} vs {len(val_misclass)}"
        )

    val_merged["outcome"] = np.where(val_merged["correct"], "Correct", "Incorrect")
    val_summary = summarize_group(val_merged, "outcome", ["Correct", "Incorrect"], METRICS)
    print_summary_table(
        val_summary,
        "Validation Image Quality: Correct vs Incorrect (n=213)",
    )

    val_comp = compare_two_groups(
        val_merged[val_merged["outcome"] == "Incorrect"],
        val_merged[val_merged["outcome"] == "Correct"],
        "Incorrect",
        "Correct",
        METRICS,
    )
    print_comparison_table(
        val_comp,
        "Validation Comparison: Incorrect (n=28) vs Correct (n=185)",
    )

    val_labels = [
        f"Correct\n(n={(val_merged['outcome'] == 'Correct').sum()})",
        f"Incorrect\n(n={(val_merged['outcome'] == 'Incorrect').sum()})",
    ]
    plot_grouped_metrics(
        val_merged,
        group_col="outcome",
        group_order=["Correct", "Incorrect"],
        group_labels=val_labels,
        colors=["#2b8cbe", "#e34a33"],
        title="Validation Predictions: Correct vs Incorrect Image Quality (n=213)",
        output_path=PLOT_VAL_FILE,
        show_points=True,
        point_alpha=0.45,
    )
    print(f"\nSaved validation correct-vs-incorrect plot:\n  {PLOT_VAL_FILE}")

    # ============================================================
    # Specific BLB / Tungro Validation Analysis
    # ============================================================
    def assign_blb_tungro_group(row):
        t = row["true_class"]
        p = row["predicted_class"]
        if t == "Bacterial Leaf Blight" and p == "Bacterial Leaf Blight":
            return "Correct BLB"
        if t == "Tungro Virus" and p == "Tungro Virus":
            return "Correct Tungro"
        if t == "Tungro Virus" and p == "Bacterial Leaf Blight":
            return "Tungro -> BLB"
        if t == "Bacterial Leaf Blight" and p == "Tungro Virus":
            return "BLB -> Tungro"
        return "Other"

    val_merged["blb_tungro_group"] = val_merged.apply(assign_blb_tungro_group, axis=1)
    bt_order = ["Correct BLB", "Correct Tungro", "Tungro -> BLB", "BLB -> Tungro"]
    bt_df = val_merged[val_merged["blb_tungro_group"].isin(bt_order)].copy()

    bt_summary = summarize_group(bt_df, "blb_tungro_group", bt_order, METRICS)
    print_summary_table(
        bt_summary,
        "BLB & Tungro Validation Subgroups Image Quality",
    )

    tungro_err_vs_corr = compare_two_groups(
        bt_df[bt_df["blb_tungro_group"] == "Tungro -> BLB"],
        bt_df[bt_df["blb_tungro_group"] == "Correct Tungro"],
        "Tungro -> BLB",
        "Correct Tungro",
        METRICS,
    )
    print_comparison_table(
        tungro_err_vs_corr,
        "Comparison: Tungro -> BLB Errors (n=11) vs Correct Tungro (n=63)",
    )

    blb_err_vs_corr = compare_two_groups(
        bt_df[bt_df["blb_tungro_group"] == "BLB -> Tungro"],
        bt_df[bt_df["blb_tungro_group"] == "Correct BLB"],
        "BLB -> Tungro",
        "Correct BLB",
        METRICS,
    )
    print_comparison_table(
        blb_err_vs_corr,
        "Comparison: BLB -> Tungro Errors (n=5) vs Correct BLB (n=42)",
    )

    bt_errors_all = bt_df[bt_df["blb_tungro_group"].isin(["Tungro -> BLB", "BLB -> Tungro"])]
    bt_correct_all = bt_df[bt_df["blb_tungro_group"].isin(["Correct BLB", "Correct Tungro"])]
    bt_combined_comp = compare_two_groups(
        bt_errors_all,
        bt_correct_all,
        "BLB<->Tungro Errors",
        "BLB/Tungro Correct",
        METRICS,
    )
    print_comparison_table(
        bt_combined_comp,
        "Comparison: All BLB<->Tungro Errors (n=16) vs Correct BLB/Tungro (n=105)",
    )

    bt_labels = [
        f"{grp}\n(n={(bt_df['blb_tungro_group'] == grp).sum()})"
        for grp in bt_order
    ]
    plot_grouped_metrics(
        bt_df,
        group_col="blb_tungro_group",
        group_order=bt_order,
        group_labels=bt_labels,
        colors=["#66c2a5", "#8da0cb", "#fc8d62", "#e78ac3"],
        title="Validation BLB & Tungro Subgroups: Correct vs Confused Image Quality",
        output_path=PLOT_BLB_TUNGRO_FILE,
        show_points=True,
        point_alpha=0.65,
    )
    print(f"\nSaved BLB/Tungro comparison plot:\n  {PLOT_BLB_TUNGRO_FILE}")

    print("\nImage quality analysis complete.")


if __name__ == "__main__":
    main()
