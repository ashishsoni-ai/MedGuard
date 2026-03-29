"""
MedGuard LangGraph Pipeline
────────────────────────────
Wires all 5 agents into a directed acyclic LangGraph graph.

Graph topology:
  START → A1_perception → A2_context → A3_llm_reasoning
        → A4_decision → A5_action → END

The MedGuardState dict flows through every node; each agent
enriches it with its output field.
"""

from typing import TypedDict, Any, Optional, List
from langgraph.graph import StateGraph, END

from core.models import (
    MedGuardState,
    PerceptionFeatures,
    ContextMemory,
    LLMReasoningOutput,
    DecisionOutput,
    ActionOutput,
)
from agents.a1_perception import perception_agent
from agents.a2_context_memory import context_memory_agent
from agents.a3_llm_reasoning import llm_reasoning_agent
from agents.a4_decision import decision_agent
from agents.a5_action import action_agent
from loguru import logger
import time


# ════════════════════════════════════════════════════════════════════════════
#  LangGraph requires a plain TypedDict as state (not Pydantic BaseModel)
#  We use a thin wrapper that maps to/from MedGuardState
# ════════════════════════════════════════════════════════════════════════════

class GraphState(TypedDict, total=False):
    frame_id: int
    raw_frame: Any                             # numpy array
    perception: Optional[PerceptionFeatures]
    context: Optional[ContextMemory]
    llm_reasoning: Optional[LLMReasoningOutput]
    decision: Optional[DecisionOutput]
    action: Optional[ActionOutput]
    pipeline_start_time: float
    errors: List[str]


def _to_graph_state(s: MedGuardState) -> GraphState:
    return GraphState(
        frame_id=s.frame_id,
        raw_frame=s.raw_frame,
        perception=s.perception,
        context=s.context,
        llm_reasoning=s.llm_reasoning,
        decision=s.decision,
        action=s.action,
        pipeline_start_time=s.pipeline_start_time,
        errors=s.errors,
    )


def _from_graph_state(gs: GraphState) -> MedGuardState:
    return MedGuardState(
        frame_id=gs.get("frame_id", 0),
        raw_frame=gs.get("raw_frame"),
        perception=gs.get("perception"),
        context=gs.get("context"),
        llm_reasoning=gs.get("llm_reasoning"),
        decision=gs.get("decision"),
        action=gs.get("action"),
        pipeline_start_time=gs.get("pipeline_start_time", time.time()),
        errors=gs.get("errors", []),
    )


# ── Node wrappers (convert TypedDict ↔ Pydantic) ────────────────────────────

def _node_a1(gs: GraphState) -> GraphState:
    state = _from_graph_state(gs)
    state = perception_agent(state)
    return _to_graph_state(state)


def _node_a2(gs: GraphState) -> GraphState:
    state = _from_graph_state(gs)
    state = context_memory_agent(state)
    return _to_graph_state(state)


def _node_a3(gs: GraphState) -> GraphState:
    state = _from_graph_state(gs)
    state = llm_reasoning_agent(state)
    return _to_graph_state(state)


def _node_a4(gs: GraphState) -> GraphState:
    state = _from_graph_state(gs)
    state = decision_agent(state)
    return _to_graph_state(state)


def _node_a5(gs: GraphState) -> GraphState:
    state = _from_graph_state(gs)
    state = action_agent(state)
    return _to_graph_state(state)


# ════════════════════════════════════════════════════════════════════════════
#  Build the graph
# ════════════════════════════════════════════════════════════════════════════

def build_pipeline() -> StateGraph:
    g = StateGraph(GraphState)

    g.add_node("a1_perception", _node_a1)
    g.add_node("a2_context_memory", _node_a2)
    g.add_node("a3_llm_reasoning", _node_a3)
    g.add_node("a4_decision", _node_a4)
    g.add_node("a5_action", _node_a5)

    g.set_entry_point("a1_perception")
    g.add_edge("a1_perception", "a2_context_memory")
    g.add_edge("a2_context_memory", "a3_llm_reasoning")
    g.add_edge("a3_llm_reasoning", "a4_decision")
    g.add_edge("a4_decision", "a5_action")
    g.add_edge("a5_action", END)

    return g.compile()


# ════════════════════════════════════════════════════════════════════════════
#  Public runner
# ════════════════════════════════════════════════════════════════════════════

# Singleton compiled graph
_pipeline = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        logger.info("[Pipeline] Compiling LangGraph pipeline...")
        _pipeline = build_pipeline()
        logger.success("[Pipeline] Ready.")
    return _pipeline


def run_frame(frame, frame_id: int = 0) -> MedGuardState:
    """
    Run one video frame through the full 5-agent pipeline.

    Args:
        frame   : numpy BGR image (from cv2.VideoCapture)
        frame_id: monotonic frame counter

    Returns:
        Fully populated MedGuardState
    """
    pipeline = get_pipeline()

    initial: GraphState = GraphState(
        frame_id=frame_id,
        raw_frame=frame,
        perception=None,
        context=None,
        llm_reasoning=None,
        decision=None,
        action=None,
        pipeline_start_time=time.time(),
        errors=[],
    )

    result_gs = pipeline.invoke(initial)
    result_state = _from_graph_state(result_gs)

    latency_ms = (time.time() - result_state.pipeline_start_time) * 1000
    logger.info(f"[Pipeline] Frame {frame_id} complete in {latency_ms:.0f}ms")
    return result_state
