"""
MedGuard FastAPI Server
────────────────────────
Endpoints:
  GET  /health          — liveness check
  POST /analyze/frame   — analyze a single base64-encoded frame
  POST /analyze/start   — start webcam / video-file processing loop
  POST /analyze/stop    — stop the processing loop
  GET  /status          — current pipeline status + last decision
"""

import asyncio
import base64
import threading
import time
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from loguru import logger
from pydantic import BaseModel

from core.pipeline import run_frame, get_pipeline
from agents.a1_perception import reset_state as reset_perception
from agents.a2_context_memory import reset_buffer

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="MedGuard API",
    description="Multi-Agent LLM pipeline for medical emergency detection",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global state ──────────────────────────────────────────────────────────────
_capture_thread: Optional[threading.Thread] = None
_stop_event = threading.Event()
_last_state = None
_frame_counter = 0


# ── Schemas ───────────────────────────────────────────────────────────────────

class FrameRequest(BaseModel):
    image_b64: str          # base64-encoded JPEG/PNG
    frame_id: Optional[int] = None


class StartRequest(BaseModel):
    source: str = "0"       # "0" for webcam, or path to video file


# ── Helpers ───────────────────────────────────────────────────────────────────

def _decode_frame(b64: str) -> np.ndarray:
    img_bytes = base64.b64decode(b64)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image")
    return frame


def _capture_loop(source: str):
    """Background thread: reads frames from webcam/file, runs pipeline."""
    global _last_state, _frame_counter
    _stop_event.clear()
    reset_perception()
    reset_buffer()

    try:
        src = int(source) if source.isdigit() else source
    except ValueError:
        src = source

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        logger.error(f"[Server] Cannot open video source: {source}")
        return

    logger.info(f"[Server] Capture started: {source}")

    while not _stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            logger.info("[Server] End of video / capture error.")
            break

        _frame_counter += 1
        state = run_frame(frame, frame_id=_frame_counter)
        _last_state = state

        # Throttle to ~10 fps if running on webcam
        time.sleep(0.05)

    cap.release()
    logger.info("[Server] Capture stopped.")


# ── Endpoints ─────────────────────────────────────────────────────────────────

from fastapi.responses import HTMLResponse

@app.get("/", response_class=HTMLResponse)
def root():
    return """
<!DOCTYPE html>
<html>
<head>
  <title>MedGuard</title>
  <style>
    body { font-family: monospace; background: #0d1117; color: #c9d1d9; padding: 40px; }
    h1   { color: #58a6ff; }
    h2   { color: #8b949e; font-size: 14px; margin-top: 0; }
    .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px;
            padding: 20px; margin: 16px 0; }
    .endpoint { color: #3fb950; font-weight: bold; }
    .method   { color: #d29922; margin-right: 8px; }
    a { color: #58a6ff; }
    .status { color: #3fb950; }
  </style>
</head>
<body>
  <h1>🚨 MedGuard API</h1>
  <h2>Multi-Agent LLM Pipeline for Medical Emergency Detection</h2>

  <div class="card">
    <p class="status">✅ Server running — Pipeline compiled and ready</p>
  </div>

  <div class="card">
    <p><span class="method">GET</span>  <span class="endpoint">/health</span> — Liveness check</p>
    <p><span class="method">GET</span>  <span class="endpoint">/status</span> — Current pipeline state + last decision</p>
    <p><span class="method">POST</span> <span class="endpoint">/analyze/frame</span> — Analyze a single base64-encoded frame</p>
    <p><span class="method">POST</span> <span class="endpoint">/analyze/start</span> — Start webcam/video processing loop</p>
    <p><span class="method">POST</span> <span class="endpoint">/analyze/stop</span>  — Stop the processing loop</p>
  </div>

  <div class="card">
    <p>📖 Interactive API docs: <a href="/docs">/docs</a> (Swagger UI)</p>
    <p>📖 ReDoc: <a href="/redoc">/redoc</a></p>
  </div>

  <div class="card">
    <b>Agents:</b><br><br>
    A1 Perception → A2 Context Memory → A3 LLM Reasoning (Gemini 2.0 Flash)
    → A4 Decision → A5 Action
  </div>
</body>
</html>
"""
    return {"status": "ok", "pipeline": "ready"}


@app.on_event("startup")
def warmup():
    """Pre-compile the LangGraph pipeline on startup."""
    get_pipeline()


@app.post("/analyze/frame")
def analyze_frame(req: FrameRequest):
    """Analyze a single base64-encoded image frame."""
    global _frame_counter
    try:
        frame = _decode_frame(req.image_b64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image decode error: {e}")

    fid = req.frame_id if req.frame_id is not None else _frame_counter + 1
    _frame_counter = fid

    state = run_frame(frame, frame_id=fid)

    dec = state.decision
    llm = state.llm_reasoning
    return {
        "frame_id": fid,
        "emergency": llm.emergency if llm else False,
        "type": llm.type.value if llm else "none",
        "confidence": llm.confidence if llm else 0.0,
        "escalate": dec.escalate if dec else False,
        "suppressed": dec.suppressed if dec else False,
        "reasoning": llm.reasoning if llm else "",
        "recommended_action": llm.recommended_action if llm else "NO_ACTION",
        "alert_sent": state.action.alert_sent if state.action else False,
        "errors": state.errors,
    }


@app.post("/analyze/start")
def start_capture(req: StartRequest):
    """Start background webcam/video processing."""
    global _capture_thread
    if _capture_thread and _capture_thread.is_alive():
        return {"status": "already_running"}

    _capture_thread = threading.Thread(
        target=_capture_loop, args=(req.source,), daemon=True
    )
    _capture_thread.start()
    return {"status": "started", "source": req.source}


@app.post("/analyze/stop")
def stop_capture():
    """Stop the background processing loop."""
    _stop_event.set()
    return {"status": "stopping"}


@app.get("/status")
def status():
    """Return current pipeline status and last decision."""
    if _last_state is None:
        return {"status": "idle", "last_decision": None}

    dec = _last_state.decision
    llm = _last_state.llm_reasoning
    return {
        "status": "running" if (_capture_thread and _capture_thread.is_alive()) else "stopped",
        "frame_id": _last_state.frame_id,
        "last_decision": {
            "emergency": llm.emergency if llm else False,
            "type": llm.type.value if llm and llm.type else "none",
            "confidence": llm.confidence if llm else 0.0,
            "escalate": dec.escalate if dec else False,
        },
    }