"""Jarvis stage 2 check: dry-run markers land where they should on the real screen.

Plays a fixed script of actions (no AI model) through ActionExecutor in DRY-RUN mode:
nothing is clicked or typed. Each action's target is marked with a blue crosshair for
2 s. The points are given in 1280x720 "screenshot" pixels, like a model would, and are
scaled to your real screen, so this checks the scaling at your 125 % display setting.

Run:  .venv\\Scripts\\python.exe experiments\\jarvis_dry_run.py
Expected: crosshairs at the exact centre, then near each corner, then near the bottom-
centre (taskbar), then the non-pointing actions as captions at the centre.
Emergency stop: Ctrl+Alt+Q / F10 (checked between actions).
"""
import time

import pyautogui

import handsfree  # noqa: F401  (sets per-monitor DPI awareness: real screen pixels)
from handsfree.jarvis.actions import ActionExecutor, Stopped, parse_action
from handsfree.jarvis.safety import StopSignal
from handsfree.mouse_control import HotKeys
from handsfree.ui import TargetMarker
import tkinter as tk

SHOT = (1280, 720)
SCRIPT = [
    {"action": "click", "x": 640, "y": 360, "reason": "exact centre of the screen"},
    {"action": "click", "x": 40, "y": 40, "reason": "near top-left corner"},
    {"action": "click", "x": 1240, "y": 40, "reason": "near top-right corner"},
    {"action": "click", "x": 1240, "y": 680, "reason": "near bottom-right corner"},
    {"action": "click", "x": 40, "y": 680, "reason": "near bottom-left corner"},
    {"action": "double_click", "x": 640, "y": 706, "reason": "taskbar, centre"},
    {"action": "scroll", "x": 640, "y": 360, "amount": -3, "reason": "scroll down"},
    {"action": "key", "keys": "ctrl+l", "reason": "focus the address bar"},
    {"action": "type", "text": "KNUST", "reason": "search text"},
    {"action": "done", "text": "Dry run finished."},
]


def main():
    screen = pyautogui.size()
    print(f"Screen {screen[0]}x{screen[1]} (real pixels); screenshot space {SHOT}")
    root = tk.Tk()
    root.withdraw()
    marker = TargetMarker(root)
    stop, hotkeys = StopSignal(), HotKeys()
    centre = (screen[0] // 2, screen[1] // 2)

    def preview(action, point):
        x, y = point or centre
        marker.show(x, y, f"{action.describe()}\n{action.reason}".strip())

    ex = ActionExecutor(screen, stop, dry_run=True, on_preview=preview)
    try:
        for data in SCRIPT:
            action = parse_action(data, SHOT)
            ex.execute(action, SHOT)
            print(f"  {ex.log[-1][0]:<34} -> screen {ex.log[-1][1]}")
            end = time.monotonic() + 2.0
            while time.monotonic() < end:
                if "stop" in hotkeys.poll():
                    stop.set("hotkey")
                root.update()
                time.sleep(0.02)
            if stop.is_set():
                raise Stopped(stop.reason)
    except Stopped as e:
        print(f"Stopped: {e}")
    finally:
        marker.hide()
        root.destroy()
    print("Nothing was clicked or typed (dry run).")


if __name__ == "__main__":
    main()
