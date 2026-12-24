"""Screenshots for Jarvis (primary monitor only).

1. VisioGlide's own overlay windows (toolbar, dwell ring, Jarvis marker...) are hidden
   from the capture only, using Windows' WDA_EXCLUDEFROMCAPTURE display affinity. The user
   still sees them, and screen recordings (e.g. a demo video) still show them, because
   the exclusion is switched on for the ~50 ms of the grab and then off again. The
   screenshot shows whatever is underneath the overlays instead.
2. The image is downscaled (default to fit 1280x800) so it costs fewer model tokens and
   runs faster on CPU. Model coordinates are in this downscaled space; actions.to_screen
   scales them back to real pixels.
Requires Windows 10 version 2004 or later for WDA_EXCLUDEFROMCAPTURE.
"""
import ctypes
import io
import time
from dataclasses import dataclass

from PIL import Image, ImageGrab

from .. import config

WDA_NONE, WDA_EXCLUDEFROMCAPTURE = 0x0, 0x11


def _set_affinity(hwnd, value):
    return bool(ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, value))


def shot_size(screen_size, max_size=config.JARVIS_SHOT_MAX):
    """Largest size that keeps the aspect ratio and fits max_size (never upscales)."""
    (sw, sh), (mw, mh) = screen_size, max_size
    scale = min(1.0, mw / sw, mh / sh)
    return max(1, round(sw * scale)), max(1, round(sh * scale))


@dataclass
class Screenshot:
    image: Image.Image          # downscaled, RGB
    screen_size: tuple          # real screen pixels it was taken from
    taken_at: float
    capture_s: float            # time spent grabbing + resizing

    @property
    def size(self):
        return self.image.size

    def png(self):
        buf = io.BytesIO()
        self.image.save(buf, format="PNG", optimize=False)
        return buf.getvalue()


class ScreenCapture:
    def __init__(self, overlay_hwnds=tuple, max_size=config.JARVIS_SHOT_MAX,
                 grab=ImageGrab.grab, set_affinity=_set_affinity):
        """overlay_hwnds: function returning the window handles to keep out of shots."""
        self.overlay_hwnds, self.max_size = overlay_hwnds, max_size
        self._grab, self._set_affinity = grab, set_affinity

    def capture(self):
        t0 = time.perf_counter()
        hidden = [h for h in self.overlay_hwnds()
                  if self._set_affinity(h, WDA_EXCLUDEFROMCAPTURE)]
        try:
            full = self._grab()
        finally:
            for h in hidden:
                self._set_affinity(h, WDA_NONE)
        size = shot_size(full.size, self.max_size)
        img = full.convert("RGB")
        if size != full.size:
            img = img.resize(size, Image.LANCZOS)
        return Screenshot(img, full.size, time.time(), time.perf_counter() - t0)
