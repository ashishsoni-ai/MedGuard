"""
MedGuard — Results Visualizer
───────────────────────────────
Generates publication-ready charts for the IEEE Access paper.

Produces:
  - Figure 2: FPR comparison bar chart (Baseline vs MedGuard)
  - Figure 3: Confidence distribution (MedGuard only)
  - Figure 4: Per-category accuracy comparison
  - Figure 5: Alert latency comparison

Usage:
    python scripts/visualize_results.py

Requires data/results/scenario_results.csv to exist.
Run run_evaluation.py first.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

RESULTS_DIR = Path("data/results")
FIGURES_DIR = Path("data/results/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# IEEE paper style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})

BLUE = "#1f77b4"
ORANGE = "#ff7f0e"
GREEN = "#2ca02c"
RED = "#d62728"


def load_data():
    csv_path = RESULTS_DIR / "scenario_results.csv"
    metrics_path = RESULTS_DIR / "metrics.json"

    if not csv_path.exists():
        print(f"❌ No results found at {csv_path}")
        print("   Run: python scripts/run_evaluation.py first")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    with open(metrics_path) as f:
        metrics = json.load(f)

    return df, metrics


def fig2_fpr_comparison(df, metrics):
    """Figure 2: FPR bar chart per scenario category."""
    categories = ["All Scenarios", "FP Triggers (12)", "True Emergencies (10)", "Edge Cases (8)"]

    def fpr_for(subset_df, system_col):
        non_emergency = subset_df[~subset_df["ground_truth_emergency"]]
        if len(non_emergency) == 0:
            return 0.0
        fp = non_emergency[system_col].sum()
        tn = (~non_emergency[system_col]).sum()
        return fp / (fp + tn) * 100 if (fp + tn) > 0 else 0.0

    valid = df[df["error"].isna()]
    fp_triggers = valid[valid["label"] == "false_positive"]
    emergencies = valid[valid["label"] == "emergency"]
    edge_cases = valid[valid["label"] == "edge_case"]

    bl_fprs = [
        metrics["baseline"]["FPR_%"],
        fpr_for(fp_triggers, "baseline_alerted"),
        fpr_for(emergencies, "baseline_alerted"),
        fpr_for(edge_cases, "baseline_alerted"),
    ]
    mg_fprs = [
        metrics["medguard"]["FPR_%"],
        fpr_for(fp_triggers, "medguard_alerted"),
        fpr_for(emergencies, "medguard_alerted"),
        fpr_for(edge_cases, "medguard_alerted"),
    ]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, bl_fprs, width, label="Rule-Based Baseline", color=ORANGE, alpha=0.85)
    bars2 = ax.bar(x + width/2, mg_fprs, width, label="MedGuard (Ours)", color=BLUE, alpha=0.85)

    ax.set_xlabel("Scenario Category")
    ax.set_ylabel("False Positive Rate (%)")
    ax.set_title("Fig. 2 — False Positive Rate: MedGuard vs. Rule-Based Baseline")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=10, ha="right")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    # Value labels
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=9, color=ORANGE)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=9, color=BLUE)

    plt.tight_layout()
    path = FIGURES_DIR / "fig2_fpr_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path}")


def fig3_tpr_comparison(df, metrics):
    """Figure 3: TPR (sensitivity) comparison — most critical metric."""
    systems = ["Rule-Based Baseline", "MedGuard (Ours)"]
    tprs = [metrics["baseline"]["TPR_%"], metrics["medguard"]["TPR_%"]]
    fprs = [metrics["baseline"]["FPR_%"], metrics["medguard"]["FPR_%"]]

    x = np.arange(len(systems))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    bars1 = ax.bar(x - width/2, tprs, width, label="TPR (Sensitivity)", color=GREEN, alpha=0.85)
    bars2 = ax.bar(x + width/2, fprs, width, label="FPR", color=RED, alpha=0.85)

    ax.set_ylabel("Rate (%)")
    ax.set_title("Fig. 3 — TPR vs. FPR: MedGuard vs. Baseline")
    ax.set_xticks(x)
    ax.set_xticklabels(systems)
    ax.set_ylim(0, 115)
    ax.legend()
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.tight_layout()
    path = FIGURES_DIR / "fig3_tpr_fpr.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path}")


def fig4_confidence_dist(df):
    """Figure 4: MedGuard confidence distribution by ground truth."""
    valid = df[df["error"].isna() & df["medguard_confidence"].notna()]
    if len(valid) == 0:
        print("  ⚠️  No confidence data available yet.")
        return

    emergency = valid[valid["ground_truth_emergency"] == True]["medguard_confidence"]
    non_emergency = valid[valid["ground_truth_emergency"] == False]["medguard_confidence"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 20)

    if len(emergency) > 0:
        ax.hist(emergency, bins=bins, alpha=0.7, label="True Emergency", color=RED)
    if len(non_emergency) > 0:
        ax.hist(non_emergency, bins=bins, alpha=0.7, label="Non-Emergency", color=BLUE)

    ax.axvline(x=0.60, color="orange", linestyle="--", linewidth=2,
               label="T_escalate = 0.60")
    ax.axvline(x=0.85, color="green", linestyle="--", linewidth=2,
               label="T_suppress = 0.85")

    ax.set_xlabel("LLM Confidence Score")
    ax.set_ylabel("Scenario Count")
    ax.set_title("Fig. 4 — MedGuard Confidence Distribution by Ground Truth")
    ax.legend()
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    path = FIGURES_DIR / "fig4_confidence_dist.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path}")


def fig5_latency(df):
    """Figure 5: Alert latency for true positives only."""
    valid = df[df["error"].isna()]
    tp_rows = valid[valid["ground_truth_emergency"] == True]

    mg_latencies = tp_rows["medguard_latency_ms"].dropna().tolist()
    bl_latencies = tp_rows["baseline_latency_ms"].dropna().tolist()

    if not mg_latencies and not bl_latencies:
        print("  ⚠️  No latency data yet (need true positive detections).")
        return

    fig, ax = plt.subplots(figsize=(7, 4))

    if bl_latencies:
        ax.scatter(range(len(bl_latencies)), sorted(bl_latencies),
                   color=ORANGE, label="Baseline", s=80, marker="^")
    if mg_latencies:
        ax.scatter(range(len(mg_latencies)), sorted(mg_latencies),
                   color=BLUE, label="MedGuard", s=80, marker="o")

    ax.set_xlabel("Scenario Index (sorted by latency)")
    ax.set_ylabel("Alert Latency (ms)")
    ax.set_title("Fig. 5 — Alert Latency on True Positive Scenarios")
    ax.legend()
    ax.yaxis.grid(True, alpha=0.3)

    plt.tight_layout()
    path = FIGURES_DIR / "fig5_latency.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path}")


def fig6_confusion_matrix(metrics):
    """Figure 6: Side-by-side confusion matrices."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    for ax, (system_key, label) in zip(axes, [
        ("baseline", "Rule-Based Baseline"),
        ("medguard", "MedGuard (Ours)")
    ]):
        m = metrics[system_key]
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])

        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: No Alert", "Pred: Alert"])
        ax.set_yticklabels(["Actual: Normal", "Actual: Emergency"])
        ax.set_title(label)

        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color=color, fontsize=14, fontweight="bold")

    plt.suptitle("Fig. 6 — Confusion Matrices", fontsize=13)
    plt.tight_layout()
    path = FIGURES_DIR / "fig6_confusion_matrices.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path}")


def main():
    print("\n" + "═" * 55)
    print("  📊 MedGuard — Results Visualizer")
    print("  Generating IEEE Access paper figures...")
    print("═" * 55 + "\n")

    df, metrics = load_data()

    print(f"  Loaded {len(df)} scenario results\n")
    print("  Generating figures:\n")

    fig2_fpr_comparison(df, metrics)
    fig3_tpr_comparison(df, metrics)
    fig4_confidence_dist(df)
    fig5_latency(df)
    fig6_confusion_matrix(metrics)

    print(f"\n  All figures saved to: {FIGURES_DIR.absolute()}")
    print("\n  Insert into paper:")
    print("  - fig2_fpr_comparison.png  → Figure 2 (FPR comparison)")
    print("  - fig3_tpr_fpr.png         → Figure 3 (TPR vs FPR)")
    print("  - fig4_confidence_dist.png → Figure 4 (confidence dist)")
    print("  - fig5_latency.png         → Figure 5 (alert latency)")
    print("  - fig6_confusion_matrices.png → Figure 6 (confusion matrix)")
    print("═" * 55)


if __name__ == "__main__":
    main()
