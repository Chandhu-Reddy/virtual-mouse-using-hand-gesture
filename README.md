# virtual-mouse-using-hand-gesture
college level program for a virtual mouse 
# Virtual Mouse Using Hand Gesture Recognition

A real-time, touchless Human-Computer Interaction (HCI) system built with **Python, OpenCV, Google MediaPipe Hands, PyAutoGUI, Flask, and SQLite**.

## Project Structure
```text
virtual_mouse_project/
├── app.py                  # Flask web server, MJPEG video stream & SQLite logger
├── gesture_controller.py   # MediaPipe 21-landmark detection & gesture state machine
├── system_actions.py       # 1-Euro adaptive smoothing filter & OS action executor
├── calibrate.py            # Pre-flight webcam, screen resolution & dependency check
├── requirements.txt        # Python package dependencies
├── README.md               # Setup and usage instructions
└── templates/
    └── index.html          # Two-stage UI (Page 1: Training, Page 2: Live HUD)
```

## Quick Setup & Run

1. **Create & Activate Virtual Environment (Python 3.10 or 3.11):**
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - Linux / macOS:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Calibration Diagnostic:**
   ```bash
   python calibrate.py
   ```

4. **Start the Web App:**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.
