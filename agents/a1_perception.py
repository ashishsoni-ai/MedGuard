"""
A1: Perception Agent
────────────────────
Runs YOLOv8n-pose on a single frame and extracts:
  - 2-D keypoints (hips, shoulders, ankles, nose)
  - Hip angle (torso-to-ground)
  - Bounding-box ratio (width / height)
  - Hip velocity (frame-over-frame pixel delta)
  - Centre-of-mass proxy (average of detected keypoints, normalised)
  - Inactivity timer (seconds since last significant movement)
"""

import math
import time
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from core.models import Keypoints, PerceptionFeatures, MedGuardState
from config.settings import settings

# ── Lazy-load YOLO so import is fast ────────────────────────────────────────
_yolo_model = None

def _get_model():
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        logger.info(f"Loading YOLO model: {settings.yolo_model}")
        _yolo_model = YOLO(settings.yolo_model)
    return _yolo_model


# ── COCO keypoint indices used by YOLOv8-pose ───────────────────────────────
KP = {
    "nose": 0,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_hip": 11,     "right_hip": 12,
    "left_ankle": 15,   "right_ankle": 16,
}

# ── Inter-frame state (module-level, reset on new video) ─────────────────────
_prev_hip_center: Optional[np.ndarray] = None
_last_motion_time: float = time.time()
_prev_time: float = time.time()


def reset_state():
    """Call between video clips / evaluation scenarios."""
    global _prev_hip_center, _last_motion_time, _prev_time
    _prev_hip_center = None
    _last_motion_time = time.time()
    _prev_time = time.time()


# ── Geometry helpers ─────────────────────────────────────────────────────────

def _angle_with_vertical(p1: np.ndarray, p2: np.ndarray) -> float:
    """Angle (degrees) between the vector p1→p2 and the vertical axis."""
    delta = p2 - p1
    if np.linalg.norm(delta) < 1e-6:
        return 0.0
    angle_rad = math.atan2(abs(delta[0]), abs(delta[1]))
    return math.degrees(angle_rad)


def _extract_kp(kps_xy: np.ndarray, kps_conf: np.ndarray, name: str) -> list:
    """Return [x, y, confidence] for a named keypoint."""
    idx = KP[name]
    if idx < len(kps_xy):
        x, y = float(kps_xy[idx][0]), float(kps_xy[idx][1])
        c = float(kps_conf[idx]) if kps_conf is not None and idx < len(kps_conf) else 0.0
        return [x, y, c]
    return [0.0, 0.0, 0.0]


# ── Main agent function ───────────────────────────────────────────────────────

def perception_agent(state: MedGuardState) -> MedGuardState:
    """
    Reads state.raw_frame (numpy BGR), writes state.perception.
    """
    global _prev_hip_center, _last_motion_time, _prev_time

    frame = state.raw_frame
    frame_id = state.frame_id
    now = time.time()

    if frame is None:
        logger.warning(f"[A1] Frame {frame_id}: no frame provided.")
        state.perception = PerceptionFeatures(frame_id=frame_id, person_detected=False)
        return state

    h, w = frame.shape[:2]

    try:
        model = _get_model()
        results = model(frame, verbose=False)
    except Exception as e:
        logger.error(f"[A1] YOLO inference error: {e}")
        state.errors.append(f"A1: {e}")
        state.perception = PerceptionFeatures(frame_id=frame_id, person_detected=False)
        return state

    # ── Pick the most-confident person detection ──────────────────────────
    best_box = None
    best_kps_xy = None
    best_kps_conf = None
    best_score = 0.0

    for r in results:
        if r.keypoints is None or r.boxes is None:
            continue
        for i, box in enumerate(r.boxes):
            score = float(box.conf[0])
            if score > best_score:
                best_score = score
                best_box = box.xyxy[0].cpu().numpy()
                kp_data = r.keypoints.xy[i].cpu().numpy()
                best_kps_xy = kp_data
                if r.keypoints.conf is not None:
                    best_kps_conf = r.keypoints.conf[i].cpu().numpy()

    if best_box is None or best_score < 0.3:
        logger.debug(f"[A1] Frame {frame_id}: no person detected.")
        state.perception = PerceptionFeatures(frame_id=frame_id, person_detected=False)
        return state

    # ── Keypoints ─────────────────────────────────────────────────────────
    kp = Keypoints(
        nose=_extract_kp(best_kps_xy, best_kps_conf, "nose"),
        left_shoulder=_extract_kp(best_kps_xy, best_kps_conf, "left_shoulder"),
        right_shoulder=_extract_kp(best_kps_xy, best_kps_conf, "right_shoulder"),
        left_hip=_extract_kp(best_kps_xy, best_kps_conf, "left_hip"),
        right_hip=_extract_kp(best_kps_xy, best_kps_conf, "right_hip"),
        left_ankle=_extract_kp(best_kps_xy, best_kps_conf, "left_ankle"),
        right_ankle=_extract_kp(best_kps_xy, best_kps_conf, "right_ankle"),
    )

    # ── Bounding box ─────────────────────────────────────────────────────
    x1, y1, x2, y2 = best_box
    bbox_w = x2 - x1
    bbox_h = y2 - y1
    bbox_ratio = float(bbox_w / bbox_h) if bbox_h > 0 else 0.0

    # ── Hip centre ───────────────────────────────────────────────────────
    lh = np.array(kp.left_hip[:2])
    rh = np.array(kp.right_hip[:2])
    hip_center = (lh + rh) / 2.0

    # ── Hip velocity ─────────────────────────────────────────────────────
    dt = max(now - _prev_time, 1e-6)
    if _prev_hip_center is not None:
        hip_velocity = float(np.linalg.norm(hip_center - _prev_hip_center) / dt)
    else:
        hip_velocity = 0.0

    # ── Inactivity timer ─────────────────────────────────────────────────
    if hip_velocity > 5.0:   # pixels/second threshold for "movement"
        _last_motion_time = now
    inactivity_seconds = now - _last_motion_time

    # ── Hip angle (torso tilt) ────────────────────────────────────────────
    ls = np.array(kp.left_shoulder[:2])
    rs = np.array(kp.right_shoulder[:2])
    shoulder_mid = (ls + rs) / 2.0
    hip_angle = _angle_with_vertical(shoulder_mid, hip_center)

    # ── Centre-of-mass proxy (normalised y) ───────────────────────────────
    valid_pts = [
        best_kps_xy[KP[k]] for k in KP
        if best_kps_conf is not None
        and KP[k] < len(best_kps_conf)
        and best_kps_conf[KP[k]] > 0.3
    ]
    com_y = float(np.mean([p[1] for p in valid_pts]) / h) if valid_pts else 0.5

    # ── Update state ──────────────────────────────────────────────────────
    _prev_hip_center = hip_center
    _prev_time = now

    state.perception = PerceptionFeatures(
        timestamp=now,
        frame_id=frame_id,
        person_detected=True,
        keypoints=kp,
        hip_angle_degrees=hip_angle,
        bbox_ratio=bbox_ratio,
        hip_velocity=hip_velocity,
        center_of_mass_y=com_y,
        bbox_width=float(bbox_w),
        bbox_height=float(bbox_h),
        inactivity_seconds=inactivity_seconds,
        raw_bbox=[float(x1), float(y1), float(x2), float(y2)],
    )

    logger.debug(
        f"[A1] Frame {frame_id} | angle={hip_angle:.1f}° "
        f"bbox_r={bbox_ratio:.2f} vel={hip_velocity:.1f} "
        f"inact={inactivity_seconds:.1f}s"
    )
    return state
