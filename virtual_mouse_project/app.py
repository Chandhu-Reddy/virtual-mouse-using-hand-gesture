import time
import sqlite3
import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request
from gesture_controller import VirtualMouseGestureEngine

app = Flask(__name__)
DB_PATH = "virtual_mouse.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tblusers (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            email TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tblprofile (
            profile_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL DEFAULT 1,
            min_cutoff REAL NOT NULL DEFAULT 1.0,
            beta REAL NOT NULL DEFAULT 0.05,
            pinch_threshold REAL NOT NULL DEFAULT 32.0,
            fist_lock_sec REAL NOT NULL DEFAULT 5.0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tblgesture_log (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            gesture_name TEXT NOT NULL,
            confidence REAL DEFAULT 0.90,
            executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def log_gesture_event(gesture_name, confidence=0.90):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO tblgesture_log (gesture_name, confidence) VALUES (?, ?)",
        (gesture_name, confidence),
    )
    conn.commit()
    conn.close()


engine = VirtualMouseGestureEngine(log_callback=log_gesture_event)
camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
camera.set(cv2.CAP_PROP_FPS, 30)

latest_state = {
    "gesture": "IDLE",
    "fingers": [0, 0, 0, 0, 0],
    "confidence": 0.0,
    "cursor": [0, 0],
    "fps": 0.0,
    "control_enabled": False,
    "screen_res": f"{engine.executor.screen_w} x {engine.executor.screen_h}",
}


def generate_frames():
    global latest_state
    prev_time = time.time()
    while True:
        success, frame = camera.read()
        if not success:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(
                frame,
                "Webcam Not Detected - Check Camera Connection",
                (45, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 180, 255),
                2,
            )
            _, buffer = cv2.imencode(".jpg", frame)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
            time.sleep(0.2)
            continue

        annotated, gesture, fingers, conf, cursor_pos, lock_prog = engine.process_frame(frame)
        now = time.time()
        fps = round(1.0 / max(now - prev_time, 1e-5), 1)
        prev_time = now

        latest_state = {
            "gesture": gesture,
            "fingers": fingers,
            "confidence": conf,
            "cursor": list(cursor_pos),
            "fps": fps,
            "control_enabled": engine.control_enabled,
            "screen_res": f"{engine.executor.screen_w} x {engine.executor.screen_h}",
        }

        _, buffer = cv2.imencode(".jpg", annotated)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/telemetry")
def telemetry():
    return jsonify(latest_state)


@app.route("/toggle_control", methods=["POST"])
def toggle_control():
    data = request.get_json(silent=True) or {}
    enabled = bool(data.get("enabled", False))
    engine.set_control_enabled(enabled)
    return jsonify({"control_enabled": engine.control_enabled})


@app.route("/logs")
def get_logs():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT log_id, gesture_name, confidence, executed_at FROM tblgesture_log ORDER BY log_id DESC LIMIT 15"
    ).fetchall()
    conn.close()
    return jsonify([
        {"id": r[0], "gesture": r[1], "confidence": r[2], "timestamp": r[3]}
        for r in rows
    ])


if __name__ == "__main__":
    init_db()
    print("[INFO] Initializing MediaPipe Hands (21 3D Landmarks, CPU Mode)...")
    print("[INFO] 1-Euro Adaptive Smoothing Filter initialized (min_cutoff=1.0, beta=0.05)")
    print("[INFO] SQLite gesture log database ready: virtual_mouse.db")
    print("[INFO] Open http://127.0.0.1:5000 in your browser")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
