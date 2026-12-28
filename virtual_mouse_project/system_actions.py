import math
import ctypes
import platform
import subprocess
import pyautogui

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0


class OneEuroFilter:
    """Adaptive low-pass filter to eliminate cursor jitter while keeping fast response."""

    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def _alpha(self, t_e, cutoff):
        r = 2 * math.pi * cutoff * t_e
        return r / (r + 1.0)

    def __call__(self, x, t):
        if self.t_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x
        t_e = max(t - self.t_prev, 1e-6)
        dx = (x - self.x_prev) / t_e
        a_d = self._alpha(t_e, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(t_e, cutoff)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None


class SystemActionExecutor:
    def __init__(self, screen_w=1920, screen_h=1080):
        try:
            self.screen_w, self.screen_h = pyautogui.size()
        except Exception:
            self.screen_w, self.screen_h = screen_w, screen_h
        self.dragging = False

    def move_cursor(self, x, y):
        clamped_x = max(0, min(self.screen_w - 1, int(x)))
        clamped_y = max(0, min(self.screen_h - 1, int(y)))
        pyautogui.moveTo(clamped_x, clamped_y)

    def left_click(self):
        pyautogui.click(button="left")

    def right_click(self):
        pyautogui.click(button="right")

    def double_click(self):
        pyautogui.doubleClick(button="left")

    def middle_click(self):
        pyautogui.click(button="middle")

    def start_drag(self):
        if not self.dragging:
            pyautogui.mouseDown(button="left")
            self.dragging = True

    def stop_drag(self):
        if self.dragging:
            pyautogui.mouseUp(button="left")
            self.dragging = False

    def scroll(self, dy):
        pyautogui.scroll(int(dy))

    def volume_up(self):
        pyautogui.press("volumeup")

    def volume_down(self):
        pyautogui.press("volumedown")

    def minimize_all_windows(self):
        sys_name = platform.system()
        if sys_name == "Windows":
            pyautogui.hotkey("win", "d")
        elif sys_name == "Darwin":
            pyautogui.hotkey("command", "option", "h", "m")
        else:
            pyautogui.hotkey("ctrl", "alt", "d")

    def lock_workstation(self):
        sys_name = platform.system()
        if sys_name == "Windows":
            ctypes.windll.user32.LockWorkStation()
        elif sys_name == "Darwin":
            subprocess.run(["pmset", "displaysleepnow"], check=False)
        else:
            subprocess.run(["loginctl", "lock-session"], check=False)
