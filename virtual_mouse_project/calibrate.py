import sys
import platform
import cv2
import mediapipe as mp
import pyautogui


def run_diagnostics():
    print("=== Virtual Mouse Hardware & Environment Diagnostic ===")
    print(f"[OK] Python Version: {platform.python_version()} | OpenCV: {cv2.__version__} | MediaPipe: {mp.__version__}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[FAIL] Camera Index 0 could not be opened. Check webcam connection or permissions.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ret, frame = cap.read()
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if not ret or frame is None:
        print("[FAIL] Camera opened, but failed to grab a valid video frame.")
        sys.exit(1)

    print(f"[OK] Camera Index 0 opened: {width}x{height} @ {fps:.1f} FPS")

    screen_w, screen_h = pyautogui.size()
    print(f"[OK] Screen Resolution detected: {screen_w}x{screen_h}")
    print(f"[OK] Operating System: {platform.system()} {platform.release()}")
    print("[PASS] All diagnostics passed. Ready to launch: python app.py")


if __name__ == "__main__":
    run_diagnostics()
