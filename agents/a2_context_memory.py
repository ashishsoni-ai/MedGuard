"""
A2: Context Memory Agent
─────────────────────────
Maintains a rolling 10-frame buffer of PerceptionFeatures.
Computes:
  - trajectory_pattern  : "sudden_drop" | "gradual_descent" | "grounded_still" |
                           "normal_activity" | "erratic_motion" | "unknown"
  - motion_consistency_score : 0 (erratic) → 1 (perfectly still)
  - Aggregate statistics: avg/max hip velocity, avg angle, avg bbox ratio
  - velocity_trend  : "decelerating" | "accelerating" | "stable"
  - position_trend  : "falling" | "grounded" | "upright"
"""

from collections import deque
from typing import Deque, List
import numpy as np
from loguru import logger

from core.models import PerceptionFeatures, ContextMemory, MedGuardState
from config.settings import settings

# ── Per-instance rolling buffer (module-level for single-camera use) ─────────
_buffer: Deque[PerceptionFeatures] = deque(maxlen=settings.frame_buffer_size)


def reset_buffer():
    """Call between evaluation scenarios."""
    _buffer.clear()


# ── Trajectory pattern classifier ────────────────────────────────────────────

def _classify_trajectory(
    frames: List[PerceptionFeatures],
    avg_velocity: float,
    max_velocity: float,
    avg_angle: float,
    avg_bbox_ratio: float,
    motion_score: float,
) -> str:
    """
    Rule-based heuristic to label the 10-frame motion pattern.
    These labels are fed as context to the LLM reasoning agent.
    """
    if len(frames) < 3:
        return "unknown"

    # Sudden drop: very high peak velocity followed by stillness
    if max_velocity > 120 and avg_velocity < 30 and motion_score > 0.6:
        return "sudden_drop"

    # Gradual descent: sustained moderate velocity, angle increasing
    angles = [f.hip_angle_degrees for f in frames]
    angle_increasing = angles[-1] > angles[0] + 10 if len(angles) >= 2 else False
    if avg_velocity > 20 and angle_increasing and avg_bbox_ratio > 0.5:
        return "gradual_descent"

    # Grounded and still: large bbox ratio, low velocity, high inactivity
    last = frames[-1]
    if avg_bbox_ratio > 0.75 and avg_velocity < 15 and last.inactivity_seconds > 3.0:
        return "grounded_still"

    # Erratic motion: high variance in velocity → seizure-like
    velocities = [f.hip_velocity for f in frames]
    vel_std = float(np.std(velocities))
    if vel_std > 40 and avg_velocity > 25:
        return "erratic_motion"

    # Normal activity: moderate movement, upright posture
    if avg_angle < 30 and avg_bbox_ratio < 0.6:
        return "normal_activity"

    return "unknown"


def _motion_consistency(frames: List[PerceptionFeatures]) -> float:
    """
    Score how consistent the stillness is over the buffer.
    1.0 = perfectly still, 0.0 = constantly moving.
    """
    if not frames:
        return 0.0
    velocities = np.array([f.hip_velocity for f in frames])
    # Normalise: 0 px/s → 1.0, 100 px/s → 0.0 (clipped)
    normalised = 1.0 - np.clip(velocities / 100.0, 0.0, 1.0)
    return float(np.mean(normalised))


def _velocity_trend(frames: List[PerceptionFeatures]) -> str:
    if len(frames) < 4:
        return "stable"
    vels = [f.hip_velocity for f in frames]
    first_half = np.mean(vels[: len(vels) // 2])
    second_half = np.mean(vels[len(vels) // 2 :])
    diff = second_half - first_half
    if diff < -10:
        return "decelerating"
    if diff > 10:
        return "accelerating"
    return "stable"


def _position_trend(frames: List[PerceptionFeatures]) -> str:
    if not frames:
        return "upright"
    last = frames[-1]
    avg_angle = np.mean([f.hip_angle_degrees for f in frames])
    if avg_angle > 60 or last.bbox_ratio > 0.8:
        return "grounded"
    if avg_angle > 35:
        return "falling"
    return "upright"


# ── Main agent function ───────────────────────────────────────────────────────

def context_memory_agent(state: MedGuardState) -> MedGuardState:
    """
    Appends latest perception frame to buffer and computes context summary.
    Writes state.context.
    """
    perc = state.perception

    if perc is None or not perc.person_detected:
        logger.debug(f"[A2] Frame {state.frame_id}: no perception data, skipping buffer update.")
        state.context = ContextMemory()
        return state

    # ── Append to rolling buffer ──────────────────────────────────────────
    _buffer.append(perc)
    frames = list(_buffer)

    # ── Aggregate stats ───────────────────────────────────────────────────
    avg_hip_vel = float(np.mean([f.hip_velocity for f in frames]))
    max_hip_vel = float(np.max([f.hip_velocity for f in frames]))
    avg_angle = float(np.mean([f.hip_angle_degrees for f in frames]))
    avg_bbox_ratio = float(np.mean([f.bbox_ratio for f in frames]))
    inactivity = frames[-1].inactivity_seconds

    motion_score = _motion_consistency(frames)
    velocity_trend = _velocity_trend(frames)
    position_trend = _position_trend(frames)
    trajectory = _classify_trajectory(
        frames, avg_hip_vel, max_hip_vel, avg_angle, avg_bbox_ratio, motion_score
    )

    state.context = ContextMemory(
        frame_buffer=frames,
        trajectory_pattern=trajectory,
        motion_consistency_score=motion_score,
        avg_hip_angle=avg_angle,
        avg_bbox_ratio=avg_bbox_ratio,
        avg_hip_velocity=avg_hip_vel,
        max_hip_velocity=max_hip_vel,
        inactivity_duration=inactivity,
        velocity_trend=velocity_trend,
        position_trend=position_trend,
    )

    logger.debug(
        f"[A2] Frame {state.frame_id} | traj={trajectory} "
        f"motion_score={motion_score:.2f} pos_trend={position_trend} "
        f"vel_trend={velocity_trend}"
    )
    return state