# MedGuard — Multi-Agent LLM Pipeline for Medical Emergency Detection

## 🏗️ Project Structure

```
medguard/
├── agents/
│   ├── a1_perception.py       # YOLOv8n-pose keypoint extraction
│   ├── a2_context_memory.py   # Rolling 10-frame buffer + trajectory analysis
│   ├── a3_llm_reasoning.py    # Gemini 2.0 Flash chain-of-thought reasoning
│   ├── a4_decision.py         # Asymmetric cost-sensitive thresholds
│   └── a5_action.py           # Email alerts + full JSON logging
├── core/
│   ├── models.py              # Shared Pydantic data models (MedGuardState)
│   └── pipeline.py            # LangGraph graph wiring all 5 agents
├── config/
│   └── settings.py            # pydantic-settings environment config
├── scripts/
│   └── evaluate.py            # 30-scenario evaluation harness
├── data/
│   ├── scenarios/             # Place your .mp4 evaluation videos here
│   └── results/               # CSV + JSON evaluation outputs
├── logs/                      # Decision logs (JSONL, one file per day)
├── main.py                    # FastAPI server
├── requirements.txt
└── .env.example               # → copy to .env and fill in keys
```

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up environment
cp .env.example .env
# Edit .env: add your GEMINI_API_KEY and email credentials

# 3. Run the API server
uvicorn main:app --reload --port 8000

# 4. Test with a webcam frame (Python)
import base64, requests, cv2
cap = cv2.VideoCapture(0)
_, frame = cap.read()
_, buf = cv2.imencode('.jpg', frame)
b64 = base64.b64encode(buf).decode()
resp = requests.post("http://localhost:8000/analyze/frame",
                     json={"image_b64": b64})
print(resp.json())

# 5. Start continuous webcam monitoring
requests.post("http://localhost:8000/analyze/start", json={"source": "0"})

# 6. Run evaluation (requires videos in data/scenarios/)
python scripts/evaluate.py
```

## 🤖 The 5 Agents

| Agent | Role | Key Output |
|-------|------|------------|
| A1 Perception | YOLOv8n-pose inference | `hip_angle`, `bbox_ratio`, `hip_velocity`, `inactivity_seconds` |
| A2 Context Memory | 10-frame rolling buffer | `trajectory_pattern`, `motion_consistency_score` |
| A3 LLM Reasoning | Gemini 2.0 Flash + CoT | `emergency`, `type`, `confidence`, `reasoning` |
| A4 Decision | Asymmetric thresholds | `escalate` (T=0.60), `suppressed` (T=0.85) |
| A5 Action | Alerts + logging | Email alert + JSONL decision log |

## 📊 Detectable Emergency Types

- `fall` — sudden loss of balance → ground impact
- `sudden_collapse` — abrupt uncontrolled drop + immediate inactivity
- `seizure_like` — high-frequency erratic movement while grounded
- `prolonged_unresponsiveness` — horizontal + motionless > 5s

## 🔧 Configuration

All settings in `.env` or `config/settings.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` | — | Required |
| `T_ESCALATE` | 0.60 | Alert threshold |
| `T_SUPPRESS` | 0.85 | High-confidence FP suppression threshold |
| `FRAME_BUFFER_SIZE` | 10 | Context memory window |
| `INACTIVITY_THRESHOLD_SECONDS` | 5.0 | Baseline inactivity threshold |
