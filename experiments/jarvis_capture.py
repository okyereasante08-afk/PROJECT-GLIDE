"""Jarvis stage 3 check: screenshots leave out VisioGlide's own overlays.

Shows the real toolbar and a Jarvis marker at the screen centre, takes 5 Jarvis
screenshots, and saves the last one to data/jarvis_logs/capture_test.png (git-ignored).
Open that image: the toolbar and the blue crosshair must NOT be in it, while you can
see both on screen during the test. Prints capture time and image size.

Run:  .venv\\Scripts\\python.exe experiments\\jarvis_capture.py
"""
import time

import pyautogui
from PIL import ImageGrab

import handsfree  # noqa: F401  (per-monitor DPI awareness)
from handsfree import config
from handsfree.jarvis.screen import ScreenCapture
from handsfree.ui import UiManager


def main():
    sw, sh = pyautogui.size()
    ui = UiManager(sw, sh)
    try:
        ui.show_toolbar("Absolute", "ready")
        ui.marker.show(sw // 2, sh // 2, "should NOT appear\nin the screenshot")
        for _ in range(15):
            ui.update()
            time.sleep(0.02)
        cap = ScreenCapture(ui.overlay_hwnds)
        times = []
        for _ in range(5):
            shot = cap.capture()
            times.append(shot.capture_s)
            ui.update()
        # ordinary grab (overlays included) = what is really on screen;
        # pyautogui.pixel cannot be used here, it does not see layered windows
        visible_on_screen = ImageGrab.grab().getpixel((sw // 2 + 22, sh // 2))
        sx, sy = shot.size
        in_shot = shot.image.getpixel((round((sw // 2 + 22) * sx / sw), sy // 2))
        out = config.JARVIS_LOG_DIR / "capture_test.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        shot.image.save(out)
        print(f"Screen {sw}x{sh} -> screenshot {sx}x{sy}, PNG {len(shot.png()) / 1024:.0f} KB")
        print(f"Capture + resize: {1000 * min(times):.0f}-{1000 * max(times):.0f} ms")
        print(f"Marker ring pixel on screen {visible_on_screen}, in screenshot {in_shot} "
              f"({'hidden OK' if in_shot != (0, 200, 255) else 'NOT hidden'})")
        print(f"Saved {out}")
    finally:
        ui.close()


if __name__ == "__main__":
    main()
