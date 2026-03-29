"""
A5: Action Agent
─────────────────
Handles two responsibilities:
  1. EMAIL ALERT  — sends async email via aiosmtplib when escalate=True
  2. JSON LOGGING — writes every decision (including suppressed FPs) to
                    logs/decisions_YYYYMMDD.jsonl

Every pipeline run is logged regardless of outcome, enabling offline
evaluation of false-positive rate and alert latency.
"""

import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path

import aiosmtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from loguru import logger

from core.models import ActionOutput, MedGuardState
from config.settings import settings


# ── Log directory ─────────────────────────────────────────────────────────────
LOG_DIR = Path(settings.log_dir)
LOG_DIR.mkdir(parents=True, exist_ok=True)


def _log_path() -> Path:
    date_str = datetime.now().strftime("%Y%m%d")
    return LOG_DIR / f"decisions_{date_str}.jsonl"


# ── JSON serialiser (handles non-serialisable types) ─────────────────────────
def _safe_json(obj):
    if isinstance(obj, float):
        return round(obj, 5)
    if hasattr(obj, "value"):          # Enum
        return obj.value
    if hasattr(obj, "__dict__"):       # Pydantic / dataclass
        return obj.__dict__
    return str(obj)


def _build_log_record(state: MedGuardState) -> dict:
    perc = state.perception
    ctx = state.context
    llm = state.llm_reasoning
    dec = state.decision

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "frame_id": state.frame_id,
        "pipeline_latency_ms": round((time.time() - state.pipeline_start_time) * 1000, 1),
        "person_detected": perc.person_detected if perc else False,
        "perception": {
            "hip_angle": perc.hip_angle_degrees if perc else None,
            "bbox_ratio": perc.bbox_ratio if perc else None,
            "hip_velocity": perc.hip_velocity if perc else None,
            "inactivity_seconds": perc.inactivity_seconds if perc else None,
        },
        "context": {
            "trajectory_pattern": ctx.trajectory_pattern if ctx else None,
            "motion_consistency": ctx.motion_consistency_score if ctx else None,
            "position_trend": ctx.position_trend if ctx else None,
            "velocity_trend": ctx.velocity_trend if ctx else None,
        },
        "llm": {
            "emergency": llm.emergency if llm else None,
            "type": llm.type.value if llm and llm.type else None,
            "confidence": llm.confidence if llm else None,
            "reasoning": llm.reasoning if llm else None,
            "recommended_action": llm.recommended_action if llm else None,
        },
        "decision": {
            "escalate": dec.escalate if dec else False,
            "suppressed": dec.suppressed if dec else False,
            "reason": dec.decision_reason if dec else None,
        },
        "errors": state.errors,
    }


# ── Email builder ─────────────────────────────────────────────────────────────

def _build_email(state: MedGuardState) -> MIMEMultipart:
    llm = state.llm_reasoning
    dec = state.decision

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"🚨 MedGuard ALERT — {llm.type.value.upper()} detected (conf={llm.confidence:.0%})"
    msg["From"] = settings.smtp_user
    msg["To"] = settings.alert_recipient

    body = f"""
MedGuard Medical Emergency Alert
══════════════════════════════════════════
Frame ID       : {state.frame_id}
Emergency Type : {llm.type.value}
Confidence     : {llm.confidence:.1%}
Action         : {llm.recommended_action}

Reasoning:
{llm.reasoning}

Decision:
{dec.decision_reason}

Pipeline latency: {round((time.time() - state.pipeline_start_time)*1000, 1)} ms
Time: {datetime.utcnow().isoformat()} UTC
══════════════════════════════════════════
This alert was generated automatically by MedGuard.
"""
    msg.attach(MIMEText(body, "plain"))
    return msg


# ── Async email sender ────────────────────────────────────────────────────────

async def _send_email_async(state: MedGuardState):
    msg = _build_email(state)
    try:
        await aiosmtplib.send(
            msg,
            hostname=settings.smtp_host,
            port=settings.smtp_port,
            username=settings.smtp_user,
            password=settings.smtp_password,
            start_tls=True,
        )
        logger.success(f"[A5] Alert email sent to {settings.alert_recipient}")
        return True
    except Exception as e:
        logger.error(f"[A5] Email send failed: {e}")
        return False


# ── Main agent function ───────────────────────────────────────────────────────

def action_agent(state: MedGuardState) -> MedGuardState:
    """
    Sends alert (if escalate=True) and logs the full decision record.
    Writes state.action.
    """
    dec = state.decision
    log_file = _log_path()

    # ── Always log ────────────────────────────────────────────────────────
    record = _build_log_record(state)
    try:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=_safe_json) + "\n")
        logger.debug(f"[A5] Logged to {log_file}")
    except Exception as e:
        logger.error(f"[A5] Logging failed: {e}")
        state.errors.append(f"A5 log: {e}")

    # ── Send email if escalating ──────────────────────────────────────────
    alert_sent = False
    alert_method = "log_only"

    if dec and dec.escalate:
        try:
            alert_sent = asyncio.run(_send_email_async(state))
            alert_method = "email" if alert_sent else "email_failed"
        except RuntimeError:
            # Already inside an event loop (e.g. FastAPI)
            loop = asyncio.get_event_loop()
            task = loop.create_task(_send_email_async(state))
            alert_method = "email_async_scheduled"
            alert_sent = True  # optimistic — task is queued
    elif dec and dec.suppressed:
        alert_method = "suppressed"
        logger.info(f"[A5] Frame {state.frame_id}: false positive suppressed.")

    state.action = ActionOutput(
        alert_sent=alert_sent,
        alert_method=alert_method,
        log_path=str(log_file),
    )
    return state
