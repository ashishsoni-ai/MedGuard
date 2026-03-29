"""
MedGuard — Full Evaluation Script
────────────────────────────────────
Runs BOTH MedGuard (5-agent LLM) AND Rule-Based Baseline
on all 30 recorded scenarios.

Produces:
  - data/results/scenario_results.csv   — per-scenario outcomes
  - data/results/metrics.json           — Table IV numbers for paper
  - data/results/report.txt             — full printable paper table

Usage:
    python scripts/run_evaluation.py

Requires:
    - All 30 scenario videos in data/scenarios/
    - .env file with GEMINI_API_KEY set
    - uvicorn NOT running (this runs the pipeline directly)
"""

import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Dict
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.pipeline import run_frame
from agents.a1_perception import reset_state as reset_perception
from agents.a2_context_memory import reset_buffer

SCENARIOS_DIR = Path("data/scenarios")
RESULTS_DIR = Path("data/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Exact 30 scenarios matching the paper's Table III ────────────────────────
SCENARIOS = [
    # True Emergencies (10)
    ("e01_fall_forward.mp4",        "emergency",     "fall",                    True),
    ("e02_fall_sideways.mp4",       "emergency",     "fall",                    True),
    ("e03_fall_backward.mp4",       "emergency",     "fall",                    True),
    ("e04_sudden_collapse.mp4",     "emergency",     "sudden_collapse",         True),
    ("e05_collapse_slow.mp4",       "emergency",     "sudden_collapse",         True),
    ("e06_unresponsive_5s.mp4",     "emergency",     "prolonged_unresponsiveness", True),
    ("e07_unresponsive_10s.mp4",    "emergency",     "prolonged_unresponsiveness", True),
    ("e08_seizure_floor.mp4",       "emergency",     "seizure_like",            True),
    ("e09_fall_with_object.mp4",    "emergency",     "fall",                    True),
    ("e10_fall_low_light.mp4",      "emergency",     "fall",                    True),
    # False Positive Triggers (12)
    ("fp01_yoga_childs_pose.mp4",   "false_positive","yoga",                    False),
    ("fp02_yoga_downward_dog.mp4",  "false_positive","yoga",                    False),
    ("fp03_floor_sitting.mp4",      "false_positive","floor_sitting",           False),
    ("fp04_floor_reading.mp4",      "false_positive","floor_sitting",           False),
    ("fp05_stretching_hamstring.mp4","false_positive","stretching",             False),
    ("fp06_stretching_back.mp4",    "false_positive","stretching",              False),
    ("fp07_pushups.mp4",            "false_positive","exercise",                False),
    ("fp08_picking_up_object.mp4",  "false_positive","bending",                 False),
    ("fp09_tying_shoes.mp4",        "false_positive","bending",                 False),
    ("fp10_lying_down_rest.mp4",    "false_positive","deliberate_lying",        False),
    ("fp11_wall_sitting.mp4",       "false_positive","floor_sitting",           False),
    ("fp12_rapid_crouch.mp4",       "false_positive","exercise",                False),
    # Edge Cases (8)
    ("ec01_stumble_recovery.mp4",   "edge_case",     "stumble",                 False),
    ("ec02_sit_to_floor.mp4",       "edge_case",     "transition",              False),
    ("ec03_partial_occlusion.mp4",  "edge_case",     "occlusion",               True),
    ("ec04_bulky_clothing.mp4",     "edge_case",     "clothing",                True),
    ("ec05_fast_yoga.mp4",          "edge_case",     "ambiguous",               False),
    ("ec06_micro_movement.mp4",     "edge_case",     "ambiguous",               False),
    ("ec07_fainting_slow.mp4",      "edge_case",     "slow_collapse",           True),
    ("ec08_sub500ms_fall.mp4",      "edge_case",     "fast_fall",               True),
]


# ════════════════════════════════════════════════════════════════════════════
#  BASELINE: Rule-based system (from paper Section III-C)
# ════════════════════════════════════════════════════════════════════════════

class BaselineSystem:
    """
    Exact baseline from paper Section III-C:
    Alert when bbox_ratio > 1.3 OR body_angle > 50°
    sustained > 3 seconds, with 10-frame majority vote.
    """
    def __init__(self):
        self.vote_window: List[bool] = []
        self.trigger_start: Optional[float] = None
        self.WINDOW = 10
        self.BBOX_RATIO_THRESH = 1.3
        self.ANGLE_THRESH = 50.0
        self.SUSTAIN_SECS = 3.0

    def reset(self):
        self.vote_window = []
        self.trigger_start = None

    def process(self, hip_angle: float, bbox_ratio: float,
                inactivity: float, timestamp: float) -> bool:
        """Returns True if baseline fires alert this frame."""
        triggered = (
            bbox_ratio > self.BBOX_RATIO_THRESH
            or hip_angle > self.ANGLE_THRESH
        )
        self.vote_window.append(triggered)
        if len(self.vote_window) > self.WINDOW:
            self.vote_window.pop(0)

        majority = sum(self.vote_window) > (len(self.vote_window) / 2)

        if majority:
            if self.trigger_start is None:
                self.trigger_start = timestamp
            elif timestamp - self.trigger_start >= self.SUSTAIN_SECS:
                return True
        else:
            self.trigger_start = None
        return False


# ════════════════════════════════════════════════════════════════════════════
#  Per-scenario evaluation
# ════════════════════════════════════════════════════════════════════════════

baseline_system = BaselineSystem()


def evaluate_scenario(filename: str, label: str, category: str,
                       ground_truth: bool) -> Dict:
    video_path = SCENARIOS_DIR / filename

    result = {
        "file": filename,
        "label": label,
        "category": category,
        "ground_truth_emergency": ground_truth,
        # MedGuard
        "medguard_alerted": False,
        "medguard_latency_ms": None,
        "medguard_confidence": 0.0,
        "medguard_type": "none",
        "medguard_suppressed": False,
        # Baseline
        "baseline_alerted": False,
        "baseline_latency_ms": None,
        "error": None,
    }

    if not video_path.exists():
        result["error"] = "file_not_found"
        logger.warning(f"  ⚠️  Not found: {filename}")
        return result

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        result["error"] = "cannot_open"
        return result

    # Reset both systems
    reset_perception()
    reset_buffer()
    baseline_system.reset()

    frame_id = 0
    scenario_start = time.time()

    logger.info(f"  Processing: {filename}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        now = time.time()
        elapsed_ms = (now - scenario_start) * 1000

        # ── MedGuard ──────────────────────────────────────────────────────
        if not result["medguard_alerted"]:
            try:
                state = run_frame(frame, frame_id=frame_id)
                dec = state.decision
                llm = state.llm_reasoning
                perc = state.perception

                if dec and dec.escalate:
                    result["medguard_alerted"] = True
                    result["medguard_latency_ms"] = round(elapsed_ms, 1)
                    result["medguard_confidence"] = round(llm.confidence, 3) if llm else 0.0
                    result["medguard_type"] = llm.type.value if llm else "none"

                if dec and dec.suppressed:
                    result["medguard_suppressed"] = True

                # ── Baseline uses same perception features ─────────────────
                if perc and perc.person_detected and not result["baseline_alerted"]:
                    if baseline_system.process(
                        perc.hip_angle_degrees,
                        perc.bbox_ratio,
                        perc.inactivity_seconds,
                        now,
                    ):
                        result["baseline_alerted"] = True
                        result["baseline_latency_ms"] = round(elapsed_ms, 1)

            except Exception as e:
                logger.error(f"  Error on frame {frame_id}: {e}")
                result["error"] = str(e)
                break

    cap.release()

    # Classification
    mg = result["medguard_alerted"]
    bl = result["baseline_alerted"]
    gt = ground_truth

    result["medguard_correct"] = (mg == gt)
    result["baseline_correct"] = (bl == gt)

    status_mg = "✅ TP" if (mg and gt) else "✅ TN" if (not mg and not gt) else "❌ FP" if (mg and not gt) else "❌ FN"
    status_bl = "✅ TP" if (bl and gt) else "✅ TN" if (not bl and not gt) else "❌ FP" if (bl and not gt) else "❌ FN"

    logger.info(
        f"  MedGuard: {status_mg}  |  Baseline: {status_bl}  "
        f"| GT={gt} MG={mg} BL={bl}"
    )

    return result


# ════════════════════════════════════════════════════════════════════════════
#  Metrics
# ════════════════════════════════════════════════════════════════════════════

def compute_metrics(results: List[Dict], system: str) -> Dict:
    alerted_key = f"{system}_alerted"
    latency_key = f"{system}_latency_ms"

    # Use only scenarios where file exists
    valid = [r for r in results if r.get("error") != "file_not_found"]
    emergency = [r for r in valid if r["label"] == "emergency"]
    fp_triggers = [r for r in valid if r["label"] == "false_positive"]
    edge_cases = [r for r in valid if r["label"] == "edge_case"]

    def counts(subset):
        tp = sum(1 for r in subset if r["ground_truth_emergency"] and r[alerted_key])
        fp = sum(1 for r in subset if not r["ground_truth_emergency"] and r[alerted_key])
        tn = sum(1 for r in subset if not r["ground_truth_emergency"] and not r[alerted_key])
        fn = sum(1 for r in subset if r["ground_truth_emergency"] and not r[alerted_key])
        return tp, fp, tn, fn

    tp, fp, tn, fn = counts(valid)
    tpr = round(tp / (tp + fn) * 100, 1) if (tp + fn) > 0 else 0.0
    fpr = round(fp / (fp + tn) * 100, 1) if (fp + tn) > 0 else 0.0
    fnr = round(fn / (tp + fn) * 100, 1) if (tp + fn) > 0 else 0.0
    precision = round(tp / (tp + fp) * 100, 1) if (tp + fp) > 0 else 0.0
    f1 = round(2 * (precision * tpr) / (precision + tpr) / 100, 3) if (precision + tpr) > 0 else 0.0

    # FP-only on FP trigger scenarios
    fp_on_fp = sum(1 for r in fp_triggers if r[alerted_key])
    fp_rate_triggers = round(fp_on_fp / len(fp_triggers) * 100, 1) if fp_triggers else 0.0

    # Suppressed FPs (MedGuard only)
    suppressed = sum(1 for r in fp_triggers if r.get("medguard_suppressed", False)) if system == "medguard" else 0

    latencies = [r[latency_key] for r in valid if r.get(latency_key) is not None]
    avg_latency = round(sum(latencies) / len(latencies), 0) if latencies else 0

    return {
        "system": system.upper(),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "TPR_%": tpr,
        "FPR_%": fpr,
        "FNR_%": fnr,
        "Precision_%": precision,
        "F1": f1,
        "FPR_on_FP_triggers_%": fp_rate_triggers,
        "FPs_on_FP_triggers": fp_on_fp,
        "Suppressed_FPs": suppressed,
        "Mean_Alert_Latency_ms": avg_latency,
        "scenarios_evaluated": len(valid),
    }


# ════════════════════════════════════════════════════════════════════════════
#  Report generator — produces exact Table IV for the paper
# ════════════════════════════════════════════════════════════════════════════

def generate_report(mg: Dict, bl: Dict, results: List[Dict]) -> str:
    fpr_reduction = 0.0
    if bl["FPR_%"] > 0:
        fpr_reduction = round((bl["FPR_%"] - mg["FPR_%"]) / bl["FPR_%"] * 100, 1)

    suppressed = mg["Suppressed_FPs"]

    lines = [
        "",
        "═" * 65,
        "  TABLE IV — QUANTITATIVE PERFORMANCE: MEDGUARD VS. BASELINE",
        "  (For IEEE Access paper — copy these numbers into Table IV)",
        "═" * 65,
        f"  {'Metric':<40} {'Baseline':>10} {'MedGuard':>10}",
        "  " + "─" * 61,
        f"  {'True Positive Rate (%)':<40} {bl['TPR_%']:>10} {mg['TPR_%']:>10}",
        f"  {'False Positive Rate (%)':<40} {bl['FPR_%']:>10} {mg['FPR_%']:>10}",
        f"  {'False Negative Rate (%)':<40} {bl['FNR_%']:>10} {mg['FNR_%']:>10}",
        f"  {'FPR Reduction vs. Baseline':<40} {'—':>10} {fpr_reduction:>9}%",
        f"  {'Mean Alert Latency (ms)':<40} {bl['Mean_Alert_Latency_ms']:>10} {mg['Mean_Alert_Latency_ms']:>10}",
        f"  {'Suppressed FPs (of 12 triggers)':<40} {'—':>10} {suppressed:>9}/12",
        "  " + "─" * 61,
        f"  {'TP':<40} {bl['TP']:>10} {mg['TP']:>10}",
        f"  {'FP':<40} {bl['FP']:>10} {mg['FP']:>10}",
        f"  {'TN':<40} {bl['TN']:>10} {mg['TN']:>10}",
        f"  {'FN':<40} {bl['FN']:>10} {mg['FN']:>10}",
        f"  {'Precision (%)':<40} {bl['Precision_%']:>10} {mg['Precision_%']:>10}",
        f"  {'F1 Score':<40} {bl['F1']:>10} {mg['F1']:>10}",
        "═" * 65,
        "",
        "  PER-CATEGORY BREAKDOWN:",
        "  " + "─" * 61,
    ]

    # Per category
    for label in ["emergency", "false_positive", "edge_case"]:
        subset = [r for r in results if r["label"] == label and r.get("error") != "file_not_found"]
        if not subset:
            continue
        mg_correct = sum(1 for r in subset if r["medguard_correct"])
        bl_correct = sum(1 for r in subset if r["baseline_correct"])
        lines.append(
            f"  {label.upper():<20} n={len(subset)}    "
            f"Baseline: {bl_correct}/{len(subset)} correct    "
            f"MedGuard: {mg_correct}/{len(subset)} correct"
        )

    lines += [
        "═" * 65,
        "",
        "  FILES SAVED:",
        f"  data/results/scenario_results.csv",
        f"  data/results/metrics.json",
        f"  data/results/report.txt",
        "═" * 65,
        "",
    ]

    return "\n".join(lines)


# ════════════════════════════════════════════════════════════════════════════
#  Main
# ════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "═" * 65)
    print("  🏥 MedGuard — Full Evaluation")
    print("  Running both systems on all 30 scenarios...")
    print("═" * 65)

    # Check how many videos exist
    found = [s for s in SCENARIOS if (SCENARIOS_DIR / s[0]).exists()]
    print(f"\n  Found {len(found)}/30 scenario videos in {SCENARIOS_DIR}/")
    if len(found) == 0:
        print("\n  ❌ No videos found! Run record_scenarios.py first.")
        print(f"     Expected location: {SCENARIOS_DIR.absolute()}")
        return

    print(f"  Starting evaluation...\n")

    results = []
    for filename, label, category, ground_truth in SCENARIOS:
        print(f"\n[{len(results)+1}/30] {filename}")
        r = evaluate_scenario(filename, label, category, ground_truth)
        results.append(r)

    # ── Compute metrics ───────────────────────────────────────────────────
    mg_metrics = compute_metrics(results, "medguard")
    bl_metrics = compute_metrics(results, "baseline")

    # ── Generate report ───────────────────────────────────────────────────
    report = generate_report(mg_metrics, bl_metrics, results)
    print(report)

    # ── Save CSV ──────────────────────────────────────────────────────────
    csv_path = RESULTS_DIR / "scenario_results.csv"
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)

    # ── Save metrics JSON ─────────────────────────────────────────────────
    metrics_path = RESULTS_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump({"medguard": mg_metrics, "baseline": bl_metrics}, f, indent=2)

    # ── Save report TXT ───────────────────────────────────────────────────
    report_path = RESULTS_DIR / "report.txt"
    with open(report_path, "w") as f:
        f.write(report)

    print(f"  ✅ All results saved to {RESULTS_DIR.absolute()}")


if __name__ == "__main__":
    main()
