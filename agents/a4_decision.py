"""
A4: Decision Agent
───────────────────
Applies asymmetric cost-sensitive thresholds to the LLM confidence score.

  T_escalate = 0.60  →  confidence ≥ 0.60  → ESCALATE  (alert)
  T_suppress  = 0.85  →  confidence ≥ 0.85 AND emergency=False → HIGH-CONF SUPPRESS

Asymmetry rationale:
  - False negatives (missing a real emergency) are far more costly than
    false positives (unnecessary alerts) in an out-of-hospital setting.
  - Therefore we set a LOW escalation threshold and a HIGH suppression threshold.

Decision matrix:
  ┌──────────────────────────────────────────────────────────────┐
  │  LLM says emergency=True  AND conf ≥ T_escalate  → ESCALATE │
  │  LLM says emergency=True  AND conf < T_escalate  → MONITOR  │
  │  LLM says emergency=False AND conf ≥ T_suppress  → SUPPRESS │
  │  LLM says emergency=False AND conf < T_suppress  → MONITOR  │
  └──────────────────────────────────────────────────────────────┘
"""

from loguru import logger

from core.models import DecisionOutput, MedGuardState
from config.settings import settings


def decision_agent(state: MedGuardState) -> MedGuardState:
    """
    Reads state.llm_reasoning, writes state.decision.
    """
    llm = state.llm_reasoning

    if llm is None:
        state.decision = DecisionOutput(
            escalate=False,
            suppressed=False,
            final_confidence=0.0,
            decision_reason="No LLM output available.",
            llm_output=None,
        )
        return state

    conf = llm.confidence
    is_emergency = llm.emergency
    T_esc = settings.t_escalate
    T_sup = settings.t_suppress

    escalate = False
    suppressed = False
    reason = ""

    if is_emergency and conf >= T_esc:
        escalate = True
        reason = (
            f"LLM classified '{llm.type}' with confidence {conf:.2f} ≥ "
            f"T_escalate({T_esc}). ESCALATING."
        )
    elif is_emergency and conf < T_esc:
        escalate = False
        reason = (
            f"LLM classified '{llm.type}' but confidence {conf:.2f} < "
            f"T_escalate({T_esc}). MONITORING (not alerting)."
        )
    elif not is_emergency and conf >= T_sup:
        suppressed = True
        reason = (
            f"LLM confident NO emergency, conf {conf:.2f} ≥ "
            f"T_suppress({T_sup}). SUPPRESSING false positive."
        )
    else:
        reason = (
            f"LLM says no emergency, conf {conf:.2f} < T_suppress({T_sup}). "
            f"MONITORING."
        )

    state.decision = DecisionOutput(
        escalate=escalate,
        suppressed=suppressed,
        final_confidence=conf,
        decision_reason=reason,
        llm_output=llm,
    )

    logger.info(
        f"[A4] Frame {state.frame_id} | escalate={escalate} "
        f"suppressed={suppressed} | {reason}"
    )
    return state
