"""
MedGuard Configuration Settings
Uses pydantic-settings for env-based config management.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class MedGuardSettings(BaseSettings):
    # ── Gemini ──────────────────────────────────────────────────────────────
    gemini_api_key: str = Field(default="YOUR_GEMINI_API_KEY_HERE", env="GEMINI_API_KEY")
    gemini_model: str = "gemini-2.0-flash"

    # ── Email (A5 Action Agent) ──────────────────────────────────────────────
    smtp_host: str = Field(default="smtp.gmail.com", env="SMTP_HOST")
    smtp_port: int = Field(default=587, env="SMTP_PORT")
    smtp_user: str = Field(default="your@gmail.com", env="SMTP_USER")
    smtp_password: str = Field(default="YOUR_APP_PASSWORD", env="SMTP_PASSWORD")
    alert_recipient: str = Field(default="alert@example.com", env="ALERT_RECIPIENT")

    # ── Decision Thresholds (A4) ─────────────────────────────────────────────
    t_escalate: float = 0.60   # Confidence >= this → escalate
    t_suppress: float = 0.85   # Confidence >= this → high-confidence suppress

    # ── Context Memory (A2) ──────────────────────────────────────────────────
    frame_buffer_size: int = 10

    # ── Perception (A1) ──────────────────────────────────────────────────────
    yolo_model: str = "yolov8n-pose.pt"
    inactivity_threshold_seconds: float = 5.0
    hip_angle_threshold: float = 45.0
    bbox_ratio_threshold: float = 0.5

    # ── Logging ──────────────────────────────────────────────────────────────
    log_dir: str = "logs"
    log_level: str = "DEBUG"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = MedGuardSettings()
