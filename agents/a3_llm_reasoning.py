"""
A3: LLM Reasoning Agent
────────────────────────
Uses Gemini 2.0 Flash with chain-of-thought reasoning to classify
whether the observed motion pattern constitutes a medical emergency.

Output is a structured JSON object with fields:
  - emergency         (bool)
  - type              (str: fall | sudden_collapse | seizure_like |
                            prolonged_unresponsiveness | none)
  - confidence        (float 0.0–1.0)
  - reasoning         (str: step-by-step CoT explanation)
  - recommended_action (str)
"""

import json
import re
import time
from typing import Optional

import google.generativeai as genai
from loguru import logger

from core.models import (
    LLMReasoningOutput,
    EmergencyType,
    MedGuardState,
    ContextMemory,
    PerceptionFeatures,
)
from config.settings import settings

# ── Initialise Gemini ─────────────────────────────────────────────────────────
genai.configure(api_key=settings.gemini_api_key)
_gemini_model = genai.GenerativeModel(settings.gemini_model)


# ════════════════════════════════════════════════════════════════════════════
#  SYSTEM PROMPT  (chain-of-thought + JSON contract)
# ════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """
You are MedGuard-Reasoner, an expert medical-emergency detection AI embedded in
a camera-based monitoring pipeline for out-of-hospital settings.

Your task is to determine whether the observed human motion constitutes a
medical emergency, using quantitative sensor features extracted by a
YOLOv8-pose skeleton tracker over the past 10 video frames.

══ EMERGENCY TYPES YOU DETECT ═══════════════════════════════════════════════
1. fall                      — sudden loss of balance leading to ground impact
2. sudden_collapse           — abrupt, uncontrolled drop with immediate inactivity
3. seizure_like              — high-frequency erratic limb movement while supine/grounded
4. prolonged_unresponsiveness — person horizontal and motionless > 5 seconds
5. none                      — no emergency (normal activity, yoga, stretching, etc.)

══ COMMON FALSE-POSITIVE SCENARIOS (do NOT alarm) ════════════════════════════
- Yoga / floor exercises: controlled, deliberate low posture + continued movement
- Sitting cross-legged or bending: bbox ratio high but smooth, intentional motion
- Stretching / push-ups: periodic alternating velocity, symmetrical posture
- Crouching to pick something up: brief grounded posture < 3 seconds
- Slow deliberate lying down: very gradual velocity, no sudden spike

══ CHAIN-OF-THOUGHT REASONING PROTOCOL ══════════════════════════════════════
You MUST reason step by step before producing a JSON answer.
Analyse the features in this exact order:
  Step 1 — POSTURE: What does the hip_angle + bbox_ratio indicate?
  Step 2 — MOTION EVENT: Was there a sudden velocity spike? Describe it.
  Step 3 — RECOVERY: After any velocity spike, did motion resume (activity)
            or did the person remain still (potential emergency)?
  Step 4 — PATTERN MATCH: Which emergency type (if any) best matches the
            trajectory_pattern + velocity_trend + position_trend?
  Step 5 — FALSE-POSITIVE CHECK: Could this be a benign activity?
            List evidence for and against.
  Step 6 — CONFIDENCE: Given Steps 1–5, what is your confidence (0.0–1.0)?

══ OUTPUT FORMAT ════════════════════════════════════════════════════════════
After your chain-of-thought, output ONLY a valid JSON block (no markdown
fences, no extra text) in this exact schema:

{
  "emergency": <true|false>,
  "type": "<fall|sudden_collapse|seizure_like|prolonged_unresponsiveness|none>",
  "confidence": <float 0.0–1.0>,
  "reasoning": "<concise 2–3 sentence summary of your chain-of-thought>",
  "recommended_action": "<one of: ALERT_EMERGENCY_SERVICES | MONITOR_CLOSELY | NO_ACTION>"
}

Confidence calibration guide:
  0.90–1.00 → Near-certain emergency
  0.70–0.89 → Probable emergency, high suspicion
  0.60–0.69 → Possible emergency, marginal evidence
  0.40–0.59 → Uncertain — lean toward benign
  0.00–0.39 → Confident it is NOT an emergency
""".strip()


# ════════════════════════════════════════════════════════════════════════════
#  Feature → natural-language prompt builder
# ════════════════════════════════════════════════════════════════════════════

def _build_user_prompt(perc: PerceptionFeatures, ctx: ContextMemory) -> str:
    return f"""
SENSOR READING — Frame {perc.frame_id}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CURRENT FRAME (A1 — Perception Agent):
  • person_detected       : {perc.person_detected}
  • hip_angle_degrees     : {perc.hip_angle_degrees:.1f}°   (0°=upright, 90°=horizontal)
  • bbox_ratio            : {perc.bbox_ratio:.3f}          (>0.7 suggests lying down)
  • hip_velocity          : {perc.hip_velocity:.1f} px/s   (>100 = rapid fall)
  • center_of_mass_y      : {perc.center_of_mass_y:.3f}    (1.0 = bottom of frame)
  • inactivity_seconds    : {perc.inactivity_seconds:.1f} s

10-FRAME CONTEXT (A2 — Context Memory Agent):
  • trajectory_pattern    : {ctx.trajectory_pattern}
  • motion_consistency    : {ctx.motion_consistency_score:.3f}  (1.0 = perfectly still)
  • avg_hip_angle         : {ctx.avg_hip_angle:.1f}°
  • avg_bbox_ratio        : {ctx.avg_bbox_ratio:.3f}
  • avg_hip_velocity      : {ctx.avg_hip_velocity:.1f} px/s
  • max_hip_velocity      : {ctx.max_hip_velocity:.1f} px/s
  • inactivity_duration   : {ctx.inactivity_duration:.1f} s
  • velocity_trend        : {ctx.velocity_trend}
  • position_trend        : {ctx.position_trend}

Now apply your chain-of-thought protocol and produce the JSON output.
""".strip()


# ════════════════════════════════════════════════════════════════════════════
#  JSON extraction helper
# ════════════════════════════════════════════════════════════════════════════

def _extract_json(raw: str) -> Optional[dict]:
    """
    Robustly extract the JSON object from the model response.
    Handles:
      - Plain JSON
      - JSON wrapped in ```json ... ``` fences
      - JSON embedded after CoT text
    """
    # Try direct parse first
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        pass

    # Strip markdown fences
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Extract the last {...} block in the response (CoT comes before it)
    matches = list(re.finditer(r"\{[^{}]*\}", raw, re.DOTALL))
    for m in reversed(matches):
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            continue

    return None


# ════════════════════════════════════════════════════════════════════════════
#  Fallback when LLM call fails
# ════════════════════════════════════════════════════════════════════════════

def _rule_based_fallback(perc: PerceptionFeatures, ctx: ContextMemory) -> LLMReasoningOutput:
    """
    Simple rule-based fallback so the pipeline never crashes.
    Used when the Gemini API is unavailable or returns unparseable output.
    """
    emergency = False
    etype = EmergencyType.NONE
    confidence = 0.1
    reason = "LLM unavailable — rule-based fallback used."

    if (
        perc.hip_angle_degrees > settings.hip_angle_threshold
        and perc.bbox_ratio > settings.bbox_ratio_threshold
        and perc.inactivity_seconds > settings.inactivity_threshold_seconds
    ):
        emergency = True
        etype = EmergencyType.FALL
        confidence = 0.65
        reason = (
            f"Fallback: angle={perc.hip_angle_degrees:.0f}°, "
            f"bbox_r={perc.bbox_ratio:.2f}, "
            f"inactivity={perc.inactivity_seconds:.1f}s"
        )

    return LLMReasoningOutput(
        emergency=emergency,
        type=etype,
        confidence=confidence,
        reasoning=reason,
        recommended_action="MONITOR_CLOSELY" if emergency else "NO_ACTION",
        raw_llm_response="[FALLBACK]",
    )


# ════════════════════════════════════════════════════════════════════════════
#  Main agent function
# ════════════════════════════════════════════════════════════════════════════

def llm_reasoning_agent(state: MedGuardState) -> MedGuardState:
    """
    Calls Gemini 2.0 Flash with the feature prompt.
    Parses structured JSON output into LLMReasoningOutput.
    Writes state.llm_reasoning.
    """
    perc = state.perception
    ctx = state.context

    # ── Guard: skip if no person detected ─────────────────────────────────
    if perc is None or not perc.person_detected:
        state.llm_reasoning = LLMReasoningOutput(
            emergency=False,
            type=EmergencyType.NONE,
            confidence=0.0,
            reasoning="No person detected in frame.",
            recommended_action="NO_ACTION",
        )
        return state

    if ctx is None:
        ctx = ContextMemory()

    user_prompt = _build_user_prompt(perc, ctx)
    full_prompt = f"{SYSTEM_PROMPT}\n\n{user_prompt}"

    raw_response = ""
    try:
        t0 = time.time()
        response = _gemini_model.generate_content(full_prompt)
        latency = time.time() - t0
        raw_response = response.text
        logger.debug(f"[A3] Gemini latency={latency*1000:.0f}ms | Frame {state.frame_id}")
        logger.debug(f"[A3] Raw response:\n{raw_response[:500]}")

        parsed = _extract_json(raw_response)
        if parsed is None:
            raise ValueError("Could not extract JSON from LLM response")

        # Validate and coerce types
        emergency = bool(parsed.get("emergency", False))
        etype_str = parsed.get("type", "none")
        try:
            etype = EmergencyType(etype_str)
        except ValueError:
            etype = EmergencyType.NONE
        confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.0))))
        reasoning = str(parsed.get("reasoning", ""))
        rec_action = str(parsed.get("recommended_action", "NO_ACTION"))

        state.llm_reasoning = LLMReasoningOutput(
            emergency=emergency,
            type=etype,
            confidence=confidence,
            reasoning=reasoning,
            recommended_action=rec_action,
            raw_llm_response=raw_response,
        )
        logger.info(
            f"[A3] Frame {state.frame_id} | emergency={emergency} "
            f"type={etype} conf={confidence:.2f}"
        )

    except Exception as e:
        logger.error(f"[A3] LLM call failed (frame {state.frame_id}): {e}")
        state.errors.append(f"A3: {e}")
        state.llm_reasoning = _rule_based_fallback(perc, ctx)
        state.llm_reasoning.raw_llm_response = raw_response or "[ERROR]"

    return state
