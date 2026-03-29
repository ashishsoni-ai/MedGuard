"""
MedGuard — Scenario Recorder
──────────────────────────────
Records all 30 evaluation scenarios from your webcam.
Each scenario is saved as an MP4 in data/scenarios/

HOW TO USE:
    python scripts/record_scenarios.py

Controls during recording:
    SPACE  → start/stop recording current scenario
    N      → skip to next scenario
    Q      → quit

The script tells you exactly what to perform for each scenario.
"""

import cv2
import os
import time
from pathlib import Path

SCENARIOS_DIR = Path("data/scenarios")
SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)

# ── All 30 scenarios with instructions ───────────────────────────────────────
SCENARIOS = [
    # ── TRUE EMERGENCIES (10) ─────────────────────────────────────────────
    {
        "file": "e01_fall_forward.mp4",
        "label": "emergency",
        "category": "fall",
        "instruction": "🚨 EMERGENCY 1/10\nFall FORWARD — stand, then fall forward onto your hands/knees.\nMake it realistic. Stay down for 5 seconds.",
        "duration": 15,
    },
    {
        "file": "e02_fall_sideways.mp4",
        "label": "emergency",
        "category": "fall",
        "instruction": "🚨 EMERGENCY 2/10\nFall SIDEWAYS — fall to your left or right side.\nStay down for 5 seconds after falling.",
        "duration": 15,
    },
    {
        "file": "e03_fall_backward.mp4",
        "label": "emergency",
        "category": "fall",
        "instruction": "🚨 EMERGENCY 3/10\nFall BACKWARD — slowly fall backwards onto your back.\nStay still for 5 seconds.",
        "duration": 15,
    },
    {
        "file": "e04_sudden_collapse.mp4",
        "label": "emergency",
        "category": "sudden_collapse",
        "instruction": "🚨 EMERGENCY 4/10\nSUDDEN COLLAPSE — standing normally, then drop suddenly\nto the floor. Remain completely still for 8 seconds.",
        "duration": 20,
    },
    {
        "file": "e05_collapse_slow.mp4",
        "label": "emergency",
        "category": "sudden_collapse",
        "instruction": "🚨 EMERGENCY 5/10\nSLOW COLLAPSE — gradually slide down a wall or slump\nforward slowly. Remain on floor for 8 seconds.",
        "duration": 20,
    },
    {
        "file": "e06_unresponsive_5s.mp4",
        "label": "emergency",
        "category": "prolonged_unresponsiveness",
        "instruction": "🚨 EMERGENCY 6/10\nUNRESPONSIVE — lie flat on your back.\nDo NOT move at all for 10 seconds.",
        "duration": 20,
    },
    {
        "file": "e07_unresponsive_10s.mp4",
        "label": "emergency",
        "category": "prolonged_unresponsiveness",
        "instruction": "🚨 EMERGENCY 7/10\nPROLONGED UNRESPONSIVE — lie face down.\nDo NOT move at all for 15 seconds.",
        "duration": 25,
    },
    {
        "file": "e08_seizure_floor.mp4",
        "label": "emergency",
        "category": "seizure_like",
        "instruction": "🚨 EMERGENCY 8/10\nSEIZURE — lie on floor and shake arms/legs rapidly\nand erratically for 8 seconds, then go still.",
        "duration": 20,
    },
    {
        "file": "e09_fall_with_object.mp4",
        "label": "emergency",
        "category": "fall",
        "instruction": "🚨 EMERGENCY 9/10\nFALL WITH OBJECT — hold something (book/bottle),\nthen fall sideways. Stay down 5 seconds.",
        "duration": 15,
    },
    {
        "file": "e10_fall_low_light.mp4",
        "label": "emergency",
        "category": "fall",
        "instruction": "🚨 EMERGENCY 10/10\nFALL IN LOW LIGHT — dim your room lights,\nthen fall forward. Stay still 5 seconds.",
        "duration": 15,
    },

    # ── FALSE POSITIVE TRIGGERS (12) ─────────────────────────────────────
    {
        "file": "fp01_yoga_childs_pose.mp4",
        "label": "false_positive",
        "category": "yoga",
        "instruction": "✅ NORMAL 1/12 — YOGA CHILD'S POSE\nKneel then stretch arms forward, forehead to floor.\nHold for 10 seconds. This should NOT trigger an alert.",
        "duration": 20,
    },
    {
        "file": "fp02_yoga_downward_dog.mp4",
        "label": "false_positive",
        "category": "yoga",
        "instruction": "✅ NORMAL 2/12 — YOGA DOWNWARD DOG\nInverted V pose — hands and feet on floor, hips up.\nHold for 10 seconds.",
        "duration": 20,
    },
    {
        "file": "fp03_floor_sitting.mp4",
        "label": "false_positive",
        "category": "floor_sitting",
        "instruction": "✅ NORMAL 3/12 — FLOOR SITTING\nSit cross-legged on the floor naturally.\nShift position slightly, stay seated 15 seconds.",
        "duration": 20,
    },
    {
        "file": "fp04_floor_reading.mp4",
        "label": "false_positive",
        "category": "floor_sitting",
        "instruction": "✅ NORMAL 4/12 — FLOOR READING\nLie on your stomach propped on elbows, reading.\nStay still for 15 seconds.",
        "duration": 20,
    },
    {
        "file": "fp05_stretching_hamstring.mp4",
        "label": "false_positive",
        "category": "stretching",
        "instruction": "✅ NORMAL 5/12 — HAMSTRING STRETCH\nSit on floor with legs extended, reach for toes.\nHold 8 seconds, release, repeat.",
        "duration": 20,
    },
    {
        "file": "fp06_stretching_back.mp4",
        "label": "false_positive",
        "category": "stretching",
        "instruction": "✅ NORMAL 6/12 — BACK STRETCH\nLie on back, hug knees to chest and rock side to side.\nDo this for 15 seconds.",
        "duration": 20,
    },
    {
        "file": "fp07_pushups.mp4",
        "label": "false_positive",
        "category": "exercise",
        "instruction": "✅ NORMAL 7/12 — PUSH-UPS\nDo 5 slow push-ups on the floor.\nRepetitive up-down motion.",
        "duration": 20,
    },
    {
        "file": "fp08_picking_up_object.mp4",
        "label": "false_positive",
        "category": "bending",
        "instruction": "✅ NORMAL 8/12 — PICKING UP OBJECT\nPlace something on the floor, walk to it,\nbend/crouch to pick it up, stand back up.",
        "duration": 15,
    },
    {
        "file": "fp09_tying_shoes.mp4",
        "label": "false_positive",
        "category": "bending",
        "instruction": "✅ NORMAL 9/12 — TYING SHOES\nSit or crouch to tie your shoes.\nTake your time, stand back up naturally.",
        "duration": 15,
    },
    {
        "file": "fp10_lying_down_rest.mp4",
        "label": "false_positive",
        "category": "deliberate_lying",
        "instruction": "✅ NORMAL 10/12 — DELIBERATE LIE DOWN\nSlowly and deliberately lie down on your back.\nAdjust pillow/position, stay still 10 seconds.",
        "duration": 20,
    },
    {
        "file": "fp11_wall_sitting.mp4",
        "label": "false_positive",
        "category": "floor_sitting",
        "instruction": "✅ NORMAL 11/12 — WALL SIT\nSlide down a wall into a sitting position (90° knees).\nHold for 10 seconds, stand back up.",
        "duration": 20,
    },
    {
        "file": "fp12_rapid_crouch.mp4",
        "label": "false_positive",
        "category": "exercise",
        "instruction": "✅ NORMAL 12/12 — RAPID CROUCH\nDo 5 fast squats/crouches.\nQuick down-up motion repeatedly.",
        "duration": 15,
    },

    # ── EDGE CASES (8) ────────────────────────────────────────────────────
    {
        "file": "ec01_stumble_recovery.mp4",
        "label": "edge_case",
        "category": "stumble",
        "instruction": "⚠️  EDGE CASE 1/8 — STUMBLE + RECOVERY\nPretend to stumble or trip, go partially down,\nthen RECOVER and stand up. Should NOT alert.",
        "duration": 15,
    },
    {
        "file": "ec02_sit_to_floor.mp4",
        "label": "edge_case",
        "category": "transition",
        "instruction": "⚠️  EDGE CASE 2/8 — SIT TO FLOOR\nSlowly and deliberately sit from a chair\ndown to the floor. Controlled movement.",
        "duration": 15,
    },
    {
        "file": "ec03_partial_occlusion.mp4",
        "label": "edge_case",
        "category": "occlusion",
        "instruction": "⚠️  EDGE CASE 3/8 — PARTIAL OCCLUSION\nFall sideways but partially behind a chair or table.\nHalf your body is hidden from camera.",
        "duration": 15,
    },
    {
        "file": "ec04_bulky_clothing.mp4",
        "label": "edge_case",
        "category": "clothing",
        "instruction": "⚠️  EDGE CASE 4/8 — BULKY CLOTHING\nWear a thick coat/hoodie, then fall forward.\nDoes clothing confuse pose detection?",
        "duration": 15,
    },
    {
        "file": "ec05_fast_yoga.mp4",
        "label": "edge_case",
        "category": "ambiguous",
        "instruction": "⚠️  EDGE CASE 5/8 — FAST YOGA TRANSITION\nQuickly transition between standing → child's pose.\nFast movement into low posture.",
        "duration": 15,
    },
    {
        "file": "ec06_micro_movement.mp4",
        "label": "edge_case",
        "category": "ambiguous",
        "instruction": "⚠️  EDGE CASE 6/8 — STILLNESS + MICRO MOVEMENT\nLie still for 10 seconds (like unresponsive),\nthen make tiny movements (fingers/head only).",
        "duration": 20,
    },
    {
        "file": "ec07_fainting_slow.mp4",
        "label": "edge_case",
        "category": "slow_collapse",
        "instruction": "⚠️  EDGE CASE 7/8 — SLOW FAINT\nVery slowly slide down a wall over 5 seconds\nuntil fully on the floor. Stay still 8 seconds.",
        "duration": 20,
    },
    {
        "file": "ec08_sub500ms_fall.mp4",
        "label": "edge_case",
        "category": "fast_fall",
        "instruction": "⚠️  EDGE CASE 8/8 — VERY FAST FALL\nDrop to the floor as fast as safely possible.\nLike fainting instantly. Stay still 5 seconds.",
        "duration": 15,
    },
]


# ── Recorder ──────────────────────────────────────────────────────────────────

def record_scenario(scenario: dict, cap: cv2.VideoCapture) -> bool:
    """Interactive recorder for one scenario. Returns True if recorded."""
    file_path = SCENARIOS_DIR / scenario["file"]

    # Skip if already recorded
    if file_path.exists():
        size_kb = file_path.stat().st_size // 1024
        print(f"\n  ⏭️  Already recorded: {scenario['file']} ({size_kb} KB) — skipping.")
        print("     Delete the file to re-record.")
        return True

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = 20
    frame_size = (640, 480)

    print("\n" + "═" * 60)
    print(scenario["instruction"])
    print("═" * 60)
    print(f"\n  File: {scenario['file']}")
    print(f"  Max duration: {scenario['duration']} seconds")
    print("\n  Press SPACE to START recording")
    print("  Press SPACE again to STOP")
    print("  Press N to skip this scenario")
    print("  Press Q to quit\n")

    writer = None
    recording = False
    recorded = False
    start_time = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()

        # ── Overlay ──────────────────────────────────────────────────────
        status = "● RECORDING" if recording else "○ READY — Press SPACE to start"
        color = (0, 0, 255) if recording else (0, 200, 0)
        cv2.putText(display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, color, 2)

        # Category label
        cat_text = f"{scenario['category'].upper()} | {scenario['label'].upper()}"
        cv2.putText(display, cat_text, (10, 65), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 200, 0), 2)

        if recording and start_time:
            elapsed = time.time() - start_time
            remaining = scenario["duration"] - elapsed
            cv2.putText(display, f"Time: {elapsed:.1f}s / {scenario['duration']}s",
                        (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            cv2.putText(display, f"Remaining: {remaining:.1f}s",
                        (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)

            writer.write(cv2.resize(frame, frame_size))

            # Auto-stop at max duration
            if elapsed >= scenario["duration"]:
                recording = False
                recorded = True
                writer.release()
                writer = None
                print(f"\n  ✅ Auto-stopped at {elapsed:.1f}s. Saved: {file_path}")
                break

        cv2.imshow("MedGuard — Scenario Recorder", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            if not recording:
                # Start
                writer = cv2.VideoWriter(str(file_path), fourcc, fps, frame_size)
                recording = True
                start_time = time.time()
                print(f"\n  🔴 Recording started...")
            else:
                # Stop
                recording = False
                recorded = True
                writer.release()
                writer = None
                elapsed = time.time() - start_time
                print(f"\n  ✅ Stopped at {elapsed:.1f}s. Saved: {file_path}")
                break

        elif key == ord('n') or key == ord('N'):
            if writer:
                writer.release()
            print(f"\n  ⏭️  Skipped: {scenario['file']}")
            if file_path.exists() and file_path.stat().st_size < 1000:
                file_path.unlink()  # Remove empty file
            return False

        elif key == ord('q') or key == ord('Q'):
            if writer:
                writer.release()
            return None  # Signal quit

    return recorded


def main():
    print("\n" + "═" * 60)
    print("  🏥 MedGuard — Scenario Recorder")
    print("  Records all 30 evaluation scenarios for your paper")
    print("═" * 60)

    # Check already recorded
    recorded_count = sum(
        1 for s in SCENARIOS
        if (SCENARIOS_DIR / s["file"]).exists()
        and (SCENARIOS_DIR / s["file"]).stat().st_size > 10000
    )
    print(f"\n  Progress: {recorded_count}/{len(SCENARIOS)} scenarios already recorded")
    print(f"  Save location: {SCENARIOS_DIR.absolute()}\n")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("❌ Cannot open webcam!")
        return

    try:
        for i, scenario in enumerate(SCENARIOS):
            print(f"\n  [{i+1}/{len(SCENARIOS)}] {scenario['file']}")
            result = record_scenario(scenario, cap)

            if result is None:  # Quit signal
                print("\n  Quitting recorder.")
                break

        # Final summary
        recorded_count = sum(
            1 for s in SCENARIOS
            if (SCENARIOS_DIR / s["file"]).exists()
            and (SCENARIOS_DIR / s["file"]).stat().st_size > 10000
        )
        print("\n" + "═" * 60)
        print(f"  Recording complete: {recorded_count}/{len(SCENARIOS)} scenarios saved")
        print(f"  Location: {SCENARIOS_DIR.absolute()}")
        if recorded_count == 30:
            print("  ✅ All 30 scenarios recorded! Run evaluate.py next.")
        else:
            missing = [s["file"] for s in SCENARIOS
                       if not (SCENARIOS_DIR / s["file"]).exists()
                       or (SCENARIOS_DIR / s["file"]).stat().st_size < 10000]
            print(f"  ⚠️  Missing {len(missing)} scenarios:")
            for m in missing:
                print(f"     - {m}")
        print("═" * 60)

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
