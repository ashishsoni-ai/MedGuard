"""
MedGuard Quick Test
────────────────────
Captures one frame from your webcam and sends it to the
running MedGuard API. Prints the full JSON response.

Run from anywhere:
    python test_webcam.py
"""

import base64
import cv2
import requests
import json

API_URL = "http://127.0.0.1:8000"

def test_single_frame():
    print("\n🔍 MedGuard — Single Frame Test")
    print("=" * 45)

    # ── Capture from webcam ──────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam. Is it connected?")
        return

    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("❌ Could not read frame from webcam.")
        return

    print(f"✅ Captured frame: {frame.shape[1]}x{frame.shape[0]} px")

    # ── Encode to base64 ─────────────────────────
    _, buf = cv2.imencode('.jpg', frame)
    b64 = base64.b64encode(buf).decode('utf-8')
    print(f"✅ Encoded frame to base64 ({len(b64)//1024} KB)")

    # ── Send to API ──────────────────────────────
    print(f"\n📡 Sending to {API_URL}/analyze/frame ...")
    try:
        resp = requests.post(
            f"{API_URL}/analyze/frame",
            json={"image_b64": b64, "frame_id": 1},
            timeout=30
        )
        resp.raise_for_status()
    except requests.exceptions.Timeout:
        print("⏱️  Request timed out (Gemini API may be slow). Try again.")
        return
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect. Is `uvicorn main:app --reload` running?")
        return

    # ── Print result ─────────────────────────────
    result = resp.json()
    print("\n📊 MedGuard Response:")
    print("=" * 45)
    print(f"  🧠 Emergency      : {result.get('emergency')}")
    print(f"  🏷️  Type           : {result.get('type')}")
    print(f"  📈 Confidence     : {result.get('confidence', 0):.1%}")
    print(f"  🚨 Escalate       : {result.get('escalate')}")
    print(f"  🔕 Suppressed     : {result.get('suppressed')}")
    print(f"  💬 Reasoning      : {result.get('reasoning', '')[:120]}...")
    print(f"  ✅ Action         : {result.get('recommended_action')}")
    print(f"  📧 Alert Sent     : {result.get('alert_sent')}")
    if result.get('errors'):
        print(f"  ⚠️  Errors         : {result.get('errors')}")
    print("=" * 45)

    # ── Save captured frame for reference ────────
    cv2.imwrite("test_frame.jpg", frame)
    print("\n💾 Frame saved as test_frame.jpg")
    print("\nFull JSON response:")
    print(json.dumps(result, indent=2))


def test_health():
    print("\n🏥 Health Check:")
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        print(f"  Status: {r.json()}")
    except Exception as e:
        print(f"  ❌ {e}")


def test_start_webcam():
    """Start continuous webcam monitoring."""
    print("\n📹 Starting continuous webcam monitoring...")
    try:
        r = requests.post(f"{API_URL}/analyze/start",
                          json={"source": "0"}, timeout=5)
        print(f"  Response: {r.json()}")
        print("  ✅ Monitoring started. Check logs/ folder for decisions.")
        print("  Run test_stop() or call POST /analyze/stop to stop.")
    except Exception as e:
        print(f"  ❌ {e}")


def test_stop_webcam():
    print("\n⏹️  Stopping webcam monitoring...")
    try:
        r = requests.post(f"{API_URL}/analyze/stop", timeout=5)
        print(f"  Response: {r.json()}")
    except Exception as e:
        print(f"  ❌ {e}")


if __name__ == "__main__":
    test_health()
    test_single_frame()

    print("\n" + "=" * 45)
    print("Other tests available in this script:")
    print("  test_start_webcam() — start live monitoring")
    print("  test_stop_webcam()  — stop live monitoring")