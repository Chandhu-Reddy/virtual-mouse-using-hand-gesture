import time
import math
import cv2
import numpy as np
import mediapipe as mp

try:
    import mediapipe.python.solutions.hands as mp_hands
    import mediapipe.python.solutions.drawing_utils as mp_draw
except (ImportError, AttributeError):
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

from system_actions import OneEuroFilter, SystemActionExecutor


class VirtualMouseGestureEngine:
    def __init__(self, screen_w=1920, screen_h=1080, log_callback=None):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.75,
            min_tracking_confidence=0.70,
        )
        self.filter_x = OneEuroFilter(min_cutoff=1.0, beta=0.05)
        self.filter_y = OneEuroFilter(min_cutoff=1.0, beta=0.05)
        self.executor = SystemActionExecutor(screen_w, screen_h)
        self.tip_ids = [4, 8, 12, 16, 20]
        self.fist_start_time = None
        self.open_hand_y_start = None
        self.last_action_time = 0.0
        self.pinch_start_time = None
        self.control_enabled = False
        self.log_callback = log_callback

    def set_control_enabled(self, enabled: bool):
        self.control_enabled = bool(enabled)
        if not self.control_enabled:
            self.executor.stop_drag()
            self.fist_start_time = None
            self.open_hand_y_start = None
            self.pinch_start_time = None

    def _emit_log(self, gesture_name, confidence=0.90):
        if self.log_callback:
            try:
                self.log_callback(gesture_name, confidence)
            except Exception:
                pass

    def get_finger_states(self, lm_list, handedness_label="Right"):
        fingers = []
        if handedness_label == "Right":
            fingers.append(1 if lm_list[4][1] < lm_list[3][1] else 0)
        else:
            fingers.append(1 if lm_list[4][1] > lm_list[3][1] else 0)

        for tip_id in self.tip_ids[1:]:
            fingers.append(1 if lm_list[tip_id][2] < lm_list[tip_id - 2][2] else 0)
        return fingers

    def process_frame(self, frame):
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        margin = 100
        cv2.rectangle(frame, (margin, margin), (w - margin, h - margin), (34, 197, 94), 2)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        active_gesture = "IDLE"
        fingers = [0, 0, 0, 0, 0]
        confidence = 0.0
        cursor_pos = (0, 0)
        lock_progress = 0.0

        if results.multi_hand_landmarks:
            hand_lms = results.multi_hand_landmarks[0]
            handedness_label = "Right"
            if results.multi_handedness:
                cls = results.multi_handedness[0].classification[0]
                handedness_label = cls.label
                confidence = round(float(cls.score), 2)

            mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
            lm_list = [
                [idx, int(lm.x * w), int(lm.y * h), lm.y]
                for idx, lm in enumerate(hand_lms.landmark)
            ]
            fingers = self.get_finger_states(lm_list, handedness_label)
            now = time.time()

            # 1. Closed Fist -> 5-second Workstation Lock Countdown
            if sum(fingers) == 0:
                if self.fist_start_time is None:
                    self.fist_start_time = now
                elapsed = now - self.fist_start_time
                lock_progress = min(1.0, elapsed / 5.0)
                rem = max(0.0, 5.0 - elapsed)
                active_gesture = f"FIST LOCK ({rem:.1f}s)"

                bar_w = int((w - 2 * margin) * lock_progress)
                cv2.rectangle(frame, (margin, h - 65), (w - margin, h - 25), (30, 41, 59), -1)
                cv2.rectangle(frame, (margin, h - 65), (margin + bar_w, h - 25), (68, 68, 239), -1)
                cv2.putText(
                    frame,
                    f"WORKSTATION LOCK IN {rem:.1f}s...",
                    (margin + 15, h - 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

                if elapsed >= 5.0:
                    if self.control_enabled:
                        self.executor.lock_workstation()
                        self._emit_log("WORKSTATION_LOCK", confidence)
                    self.fist_start_time = None
                    active_gesture = "WORKSTATION_LOCKED"

                return frame, active_gesture, fingers, confidence, cursor_pos, lock_progress
            else:
                self.fist_start_time = None

            # 2. Full Open Hand Top-to-Bottom Swipe -> Minimize All Windows
            if sum(fingers) == 5:
                wrist_y = lm_list[0][3]
                if self.open_hand_y_start is None:
                    self.open_hand_y_start = wrist_y
                elif (wrist_y - self.open_hand_y_start > 0.25) and (now - self.last_action_time > 1.5):
                    if self.control_enabled:
                        self.executor.minimize_all_windows()
                        self._emit_log("MINIMIZE_ALL", confidence)
                    self.last_action_time = now
                    self.open_hand_y_start = None
                    active_gesture = "MINIMIZE_ALL"
                else:
                    active_gesture = "OPEN_HAND_READY"
                return frame, active_gesture, fingers, confidence, cursor_pos, lock_progress
            else:
                self.open_hand_y_start = None

            ix, iy = lm_list[8][1], lm_list[8][2]
            tx, ty = lm_list[4][1], lm_list[4][2]
            mx, my = lm_list[12][1], lm_list[12][2]

            # 3. Cursor Movement (Index finger only)
            if fingers == [0, 1, 0, 0, 0]:
                sx = self.filter_x(np.interp(ix, (margin, w - margin), (0, self.executor.screen_w)), now)
                sy = self.filter_y(np.interp(iy, (margin, h - margin), (0, self.executor.screen_h)), now)
                cursor_pos = (int(sx), int(sy))
                if self.control_enabled:
                    self.executor.move_cursor(sx, sy)
                active_gesture = "CURSOR_MOVE"

            # 4. Left Click & Drag-and-Drop (Index + Thumb Pinch)
            pinch_dist = math.hypot(ix - tx, iy - ty)
            if fingers[1] == 1 and pinch_dist < 32:
                cv2.line(frame, (ix, iy), (tx, ty), (34, 197, 94), 3)
                if self.pinch_start_time is None:
                    self.pinch_start_time = now
                elif now - self.pinch_start_time > 0.45:
                    if self.control_enabled:
                        self.executor.start_drag()
                    active_gesture = "DRAG_HOLD"
            else:
                if self.pinch_start_time is not None:
                    if now - self.pinch_start_time <= 0.45:
                        if self.control_enabled:
                            self.executor.left_click()
                            self._emit_log("LEFT_CLICK", confidence)
                        active_gesture = "LEFT_CLICK"
                    else:
                        if self.control_enabled:
                            self.executor.stop_drag()
                            self._emit_log("DRAG_DROP", confidence)
                        active_gesture = "DRAG_RELEASE"
                    self.pinch_start_time = None

            # 5. Right Click (Middle + Thumb Pinch)
            if fingers[2] == 1 and math.hypot(mx - tx, my - ty) < 32 and (now - self.last_action_time > 0.5):
                if self.control_enabled:
                    self.executor.right_click()
                    self._emit_log("RIGHT_CLICK", confidence)
                self.last_action_time = now
                active_gesture = "RIGHT_CLICK"

            # 6. Double Click (Index + Middle Touch)
            if fingers == [0, 1, 1, 0, 0] and math.hypot(ix - mx, iy - my) < 28 and (now - self.last_action_time > 0.7):
                if self.control_enabled:
                    self.executor.double_click()
                    self._emit_log("DOUBLE_CLICK", confidence)
                self.last_action_time = now
                active_gesture = "DOUBLE_CLICK"

            # 7. Scroll Mode (Index + Middle Spread)
            elif fingers == [0, 1, 1, 0, 0] and math.hypot(ix - mx, iy - my) >= 28:
                scroll_dy = 40 if iy < h // 2 else -40
                if self.control_enabled:
                    self.executor.scroll(scroll_dy)
                active_gesture = "SCROLL_UP" if scroll_dy > 0 else "SCROLL_DOWN"

            # 8. Volume Control (Index + Pinky Rock-On)
            elif fingers == [0, 1, 0, 0, 1] and (now - self.last_action_time > 0.25):
                if iy < h // 2:
                    if self.control_enabled:
                        self.executor.volume_up()
                    active_gesture = "VOLUME_UP"
                else:
                    if self.control_enabled:
                        self.executor.volume_down()
                    active_gesture = "VOLUME_DOWN"
                self.last_action_time = now

            # 9. Middle Click (Index + Middle + Ring Extended)
            elif fingers == [0, 1, 1, 1, 0] and (now - self.last_action_time > 0.6):
                if self.control_enabled:
                    self.executor.middle_click()
                    self._emit_log("MIDDLE_CLICK", confidence)
                self.last_action_time = now
                active_gesture = "MIDDLE_CLICK"

        mode_label = "OS CONTROL: ACTIVE" if self.control_enabled else "TRAINING MODE (OS SAFE)"
        badge_color = (34, 197, 94) if self.control_enabled else (56, 189, 248)
        cv2.putText(frame, f"GESTURE: {active_gesture}", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        cv2.putText(frame, mode_label, (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.65, badge_color, 2)

        return frame, active_gesture, fingers, confidence, cursor_pos, lock_progress
