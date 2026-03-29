"""
MedGuard Core Data Models
Shared Pydantic schemas flowing through the LangGraph pipeline.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum
import time


class EmergencyType(str, Enum):
    FALL = "fall"
    SUDDEN_COLLAPSE = "sudden_collapse"
    SEIZURE_LIKE = "seizure_like"
    PROLONGED_UNRESPONSIVENESS = "prolonged_unresponsiveness"
    NONE = "none"


class Keypoints(BaseModel):
    """Raw YOLOv8-pose keypoint output for one person."""
    left_hip: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])   # [x, y, conf]
    right_hip: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    left_shoulder: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    right_shoulder: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    left_ankle: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    right_ankle: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    nose: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class PerceptionFeatures(BaseModel):
    """Output of A1: Perception Agent."""
    timestamp: float = Field(default_factory=time.time)
    frame_id: int = 0
    person_detected: bool = False
    keypoints: Optional[Keypoints] = None
    hip_angle_degrees: float = 0.0        # Torso-to-ground angle
    bbox_ratio: float = 0.0               # width/height of bounding box
    hip_velocity: float = 0.0             # pixels/frame
    center_of_mass_y: float = 0.0         # normalized 0-1, 1=bottom
    bbox_width: float = 0.0
    bbox_height: float = 0.0
    inactivity_seconds: float = 0.0
    raw_bbox: Optional[List[float]] = None  # [x1, y1, x2, y2]


class ContextMemory(BaseModel):
    """Output of A2: Context Memory Agent."""
    frame_buffer: List[PerceptionFeatures] = Field(default_factory=list)
    trajectory_pattern: str = "unknown"   # e.g. "gradual_descent", "sudden_drop"
    motion_consistency_score: float = 0.0  # 0=erratic, 1=consistent stillness
    avg_hip_angle: float = 0.0
    avg_bbox_ratio: float = 0.0
    avg_hip_velocity: float = 0.0
    max_hip_velocity: float = 0.0
    inactivity_duration: float = 0.0
    velocity_trend: str = "stable"         # "decelerating", "accelerating", "stable"
    position_trend: str = "upright"        # "falling", "grounded", "upright"


class LLMReasoningOutput(BaseModel):
    """Structured JSON output of A3: LLM Reasoning Agent."""
    emergency: bool
    type: EmergencyType
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    recommended_action: str
    raw_llm_response: Optional[str] = None


class DecisionOutput(BaseModel):
    """Output of A4: Decision Agent."""
    escalate: bool
    suppressed: bool
    final_confidence: float
    decision_reason: str
    llm_output: LLMReasoningOutput


class ActionOutput(BaseModel):
    """Output of A5: Action Agent."""
    alert_sent: bool
    alert_method: str   # "email" | "log_only" | "suppressed"
    log_path: str
    timestamp: float = Field(default_factory=time.time)


class MedGuardState(BaseModel):
    """
    Full LangGraph pipeline state — passed between all 5 agents.
    Each agent reads what it needs and writes its output field.
    """
    # Input
    frame_id: int = 0
    raw_frame: Optional[Any] = None        # numpy array (not serialised)

    # Agent outputs
    perception: Optional[PerceptionFeatures] = None
    context: Optional[ContextMemory] = None
    llm_reasoning: Optional[LLMReasoningOutput] = None
    decision: Optional[DecisionOutput] = None
    action: Optional[ActionOutput] = None

    # Pipeline metadata
    pipeline_start_time: float = Field(default_factory=time.time)
    errors: List[str] = Field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True  # allows numpy arrays
