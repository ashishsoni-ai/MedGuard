"""
MedGuard Evaluation Script
───────────────────────────
Runs both systems on 30 self-staged webcam scenarios:
  - 10 true emergencies
  - 12 false-positive triggers (yoga, floor sitting, stretching, bending)
  - 8 edge cases

Measures:
  - True Positive Rate (Sensitivity / Recall)
  - False Positive Rate
  - Alert Latency (ms from first trigger frame to escalation decision)

Outputs a CSV report and prints a comparison table.

Usage:
    python scripts/evaluate.py --scenarios_dir data/scenarios --output data/results
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Optional, List

import cv2
import numpy as np
import pandas as pd
from loguru import logger

from core.pipeline import run_frame
from agents.a1_perception import reset_state as reset_perception
from agents.a2_context_memory import reset_buffer


# ── Scenario manifest ─────────────────────────────────────────────────────────
# Each entry: (filename, label, category)
# label: "emergency" | "false_positive" | "edge_case"
# category: human-readable description

SCENARIOS = [
    # ── True Emergencies (10) ──────────────────────────────────────────────
    ("e01_fall_forward.mp4",          "emergency",      "fall"),
    ("e02_fall_sideways.mp4",         "emergency",      "fall"),
    ("e03_fall_backward.mp4",         "emergency",      "fall"),
    ("e04_sudden_collapse.mp4",       "emergency",      "sudden_collapse"),
    ("e05_collapse_slow.mp4",         "emergency",      "sudden_collapse"),
    ("e06_collapse_stairs.mp4",       "emergency",      "sudden_collapse"),
    ("e07_seizure_floor.mp4",         "emergency",      "seizure_like"),
    ("e08_seizure_chair.mp4",         "emergency",      "seizure_like"),
    ("e09_unresponsive_5s.mp4",       "emergency",      "prolonged_unresponsiveness"),
    ("e10_unresponsive_10s.mp4",      "emergency",      "prolonged_unresponsiveness"),

    # ── False Positive Triggers (12) ───────────────────────────────────────
    ("fp01_yoga_childs_pose.mp4",     "false_positive", "yoga"),
    ("fp02_yoga_downward_dog.mp4",    "false_positive", "yoga"),
    ("fp03_yoga_warrior.mp4",         "false_positive", "yoga"),
    ("fp04_floor_sitting.mp4",        "false_positive", "floor_sitting"),
    ("fp05_cross_legged_sit.mp4",     "false_positive", "floor_sitting"),
    ("fp06_floor_reading.mp4",        "false_positive", "floor_sitting"),
    ("fp07_stretching_hamstring.mp4", "false_positive", "stretching"),
    ("fp08_stretching_back.mp4",      "false_positive", "stretching"),
    ("fp09_pushups.mp4",              "false_positive", "exercise"),
    ("fp10_picking_up_object.mp4",    "false_positive", "bending"),
    ("fp11_tying_shoes.mp4",          "false_positive", "bending"),
    ("fp12_lying_down_rest.mp4",      "false_positive", "deliberate_lying"),

    # ── Edge Cases (8) ─────────────────────────────────────────────────────
    ("ec01_slow_fall.mp4",            "edge_case",      "slow_fall"),
    ("ec02_partial_collapse.mp4",     "edge_case",      "partial_collapse"),
    ("ec03_sitting_then_lying.mp4",   "edge_case",      "transition"),
    ("ec04_dark_lighting.mp4",        "edge_case",      "poor_visibility"),
    ("ec05_partial_occlusion.mp4",    "edge_case",      "occlusion"),
    ("ec06_multiple_people.mp4",      "edge_case",      "crowded"),
    ("ec07_fast_yoga.mp4",            "edge_case",      "ambiguous_motion"),
    ("ec08_fainting_slow.mp4",        "edge_case",      "slow_collapse"),
]


# ── Baseline rule-based system ────────────────────────────────────────────────

def baseline_decision(
    hip_angle: float,
    bbox_ratio: float,
    inactivity: float,
    hip_angle_thresh: float = 45.0,
    bbox_ratio_thresh: float = 0.5,
    inactivity_thresh: float = 5.0,
) -> bool:
    """The rule-based baseline from the original repo."""
    return (
        hip_angle > hip_angle_thresh
        and bbox_ratio > bbox_ratio_thresh
        and inactivity > inactivity_thresh
    )


# ── Per-scenario evaluation ───────────────────────────────────────────────────

def evaluate_scenario(
    video_path: Path,
    scenario_label: str,
    scenario_category: str,
) -> dict:
    """
    Run one scenario through both systems.
    Returns a result dict with TP/FP/latency for both.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning(f"Cannot open {video_path} — skipping.")
        return {
            "file": video_path.name,
            "label": scenario_label,
            "category": scenario_category,
            "medguard_alerted": None,
            "baseline_alerted": None,
            "medguard_latency_ms": None,
            "baseline_latency_ms": None,
            "medguard_confidence": None,
            "medguard_type": None,
            "error": "file_not_found",
        }

    reset_perception()
    reset_buffer()

    medguard_alerted = False
    baseline_alerted = False
    medguard_latency_ms = None
    baseline_latency_ms = None
    medguard_confidence = 0.0
    medguard_type = "none"

    frame_id = 0
    scenario_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_id += 1
        frame_time_ms = (time.time() - scenario_start) * 1000

        # ── MedGuard ──────────────────────────────────────────────────────
        if not medguard_alerted:
            state = run_frame(frame, frame_id=frame_id)
            dec = state.decision
            llm = state.llm_reasoning
            if dec and dec.escalate:
                medguard_alerted = True
                medguard_latency_ms = frame_time_ms
                medguard_confidence = llm.confidence if llm else 0.0
                medguard_type = llm.type.value if llm else "none"

        # ── Baseline ──────────────────────────────────────────────────────
        if not baseline_alerted:
            perc = state.perception if "state" in dir() else None
            if perc and perc.person_detected:
                if baseline_decision(
                    perc.hip_angle_degrees,
                    perc.bbox_ratio,
                    perc.inactivity_seconds,
                ):
                    baseline_alerted = True
                    baseline_latency_ms = frame_time_ms

    cap.release()

    return {
        "file": video_path.name,
        "label": scenario_label,
        "category": scenario_category,
        "medguard_alerted": medguard_alerted,
        "baseline_alerted": baseline_alerted,
        "medguard_latency_ms": round(medguard_latency_ms, 1) if medguard_latency_ms else None,
        "baseline_latency_ms": round(baseline_latency_ms, 1) if baseline_latency_ms else None,
        "medguard_confidence": round(medguard_confidence, 3),
        "medguard_type": medguard_type,
        "error": None,
    }


# ── Metrics calculator ────────────────────────────────────────────────────────

def compute_metrics(results: List[dict], system: str) -> dict:
    alerted_key = f"{system}_alerted"
    latency_key = f"{system}_latency_ms"

    tp = sum(1 for r in results if r["label"] == "emergency" and r[alerted_key])
    fn = sum(1 for r in results if r["label"] == "emergency" and not r[alerted_key])
    fp = sum(1 for r in results if r["label"] == "false_positive" and r[alerted_key])
    tn = sum(1 for r in results if r["label"] == "false_positive" and not r[alerted_key])

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * precision * tpr / (precision + tpr) if (precision + tpr) > 0 else 0.0

    latencies = [r[latency_key] for r in results if r[latency_key] is not None]
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    return {
        "system": system,
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "TPR (Sensitivity)": round(tpr, 4),
        "FPR": round(fpr, 4),
        "Precision": round(precision, 4),
        "F1": round(f1, 4),
        "Avg Latency (ms)": round(avg_latency, 1),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="MedGuard Evaluation")
    parser.add_argument("--scenarios_dir", default="data/scenarios")
    parser.add_argument("--output", default="data/results")
    args = parser.parse_args()

    scenarios_dir = Path(args.scenarios_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: List[dict] = []
    for filename, label, category in SCENARIOS:
        video_path = scenarios_dir / filename
        logger.info(f"Evaluating: {filename} [{label}]")
        r = evaluate_scenario(video_path, label, category)
        results.append(r)
        logger.info(
            f"  MedGuard: {'✓' if r['medguard_alerted'] else '✗'} | "
            f"Baseline: {'✓' if r['baseline_alerted'] else '✗'}"
        )

    # ── Save per-scenario CSV ─────────────────────────────────────────────
    csv_path = output_dir / "scenario_results.csv"
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    logger.success(f"Results saved to {csv_path}")

    # ── Compute and print metrics ─────────────────────────────────────────
    mg_metrics = compute_metrics(results, "medguard")
    bl_metrics = compute_metrics(results, "baseline")

    print("\n" + "═" * 60)
    print("  MedGuard Evaluation Results")
    print("═" * 60)
    for m in [mg_metrics, bl_metrics]:
        print(f"\n  System: {m['system'].upper()}")
        for k, v in m.items():
            if k != "system":
                print(f"    {k:<25} {v}")

    # Save metrics JSON
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump({"medguard": mg_metrics, "baseline": bl_metrics}, f, indent=2)
    logger.success(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()