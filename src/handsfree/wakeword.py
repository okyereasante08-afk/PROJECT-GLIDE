"""Wake word: say "hey Jarvis" to start a spoken Jarvis task, without dwelling on the button.

Uses openWakeWord (PRETRAINED, third party, Apache-2.0): a small ONNX model ("hey_jarvis")
that scores every 80 ms of 16 kHz audio from 0 to 1. Runs on the CPU, offline after the
models are downloaded once (a few MB, kept inside the openwakeword package folder).

Developed for this project: WakeTrigger (threshold + cooldown + consecutive frames, so one
utterance fires once) and the listener thread that resamples the microphone and pauses
while Dictation records (one owner of the microphone at a time).
"""
import queue
import threading
import time

import numpy as np

from . import config
from .speech import WHISPER_RATE, resample

FRAME = 1280   # openWakeWord wants 80 ms frames at 16 kHz


class FrameBuffer:
    """Collects 16 kHz float audio and hands out whole int16 frames of FRAME samples."""

    def __init__(self, frame=FRAME):
        self.frame = frame
        self._buf = np.zeros(0, np.float32)

    def push(self, audio16k):
        self._buf = np.concatenate([self._buf, np.asarray(audio16k, np.float32).ravel()])
        frames = []
        while self._buf.size >= self.frame:
            chunk, self._buf = self._buf[:self.frame], self._buf[self.frame:]
            frames.append((np.clip(chunk, -1.0, 1.0) * 32767).astype(np.int16))
        return frames

    def clear(self):
        self._buf = np.zeros(0, np.float32)


class WakeTrigger:
    """Fires once when the score stays >= threshold for `frames` frames in a row,
    then not again for cooldown_s (one "hey Jarvis" gives several high frames).
    Starting values, not tuned with users: accents and soft voices may need a lower
    threshold, which also means more false starts."""

    def __init__(self, threshold=config.WAKE_THRESHOLD, frames=config.WAKE_FRAMES,
                 cooldown_s=config.WAKE_COOLDOWN_S):
        self.threshold, self.frames, self.cooldown_s = threshold, frames, cooldown_s
        self._run = 0
        self._last_fire = None
        self.best = 0.0           # highest score seen (for checks and tuning)

    def update(self, score, t):
        self.best = max(self.best, score)
        self._run = self._run + 1 if score >= self.threshold else 0
        if self._run < self.frames:
            return False
        if self._last_fire is not None and t - self._last_fire < self.cooldown_s:
            return False
        self._last_fire, self._run = t, 0
        return True

    def reset(self):
        self._run = 0


class WakeWord:
    """Background listener. States: loading -> listening <-> paused (or error).
    poll() returns True once per detection. The app pauses it while Dictation records
    or Jarvis runs, so only one thing uses the microphone (and the CPU) at a time."""

    def __init__(self, model_name=config.WAKE_MODEL):
        self.model_name = model_name
        self.state, self.error = "loading", None
        self.trigger = WakeTrigger()
        self._model = None
        self._stream, self._rate = None, None
        self._audio = queue.Queue(maxsize=50)   # ~5 s of blocks; drop if the CPU lags
        self._frames = FrameBuffer()
        self._heard = threading.Event()
        self._want_listen = True
        self._lock = threading.Lock()
        self._stop = threading.Event()
        threading.Thread(target=self._load, daemon=True).start()

    # --- model ---
    def _load(self):
        try:
            from openwakeword.model import Model
            from openwakeword.utils import download_models
            download_models(model_names=[self.model_name])   # skipped if already there
            self._model = Model(wakeword_models=[self.model_name],
                                inference_framework="onnx")
            threading.Thread(target=self._worker, daemon=True).start()
            with self._lock:
                if self._want_listen:
                    self._open()          # sets "listening"
                else:
                    self.state = "paused"
        except Exception as exc:  # no internet on first run, no microphone, ...
            self.state, self.error = "error", exc
            print(f"Wake word unavailable: {exc}")

    def score(self, frame):
        """Score one int16 FRAME-sample frame (0..1)."""
        scores = self._model.predict(frame)
        return float(max(scores.values())) if scores else 0.0

    # --- microphone ---
    def _open(self):
        import sounddevice as sd
        dev = config.MIC_DEVICE
        self._rate = int(sd.query_devices(dev, kind="input")["default_samplerate"])
        self._stream = sd.InputStream(samplerate=self._rate, channels=1, dtype="float32",
                                      blocksize=int(self._rate * 0.08),
                                      callback=self._on_audio, device=dev)
        self._stream.start()
        self.state = "listening"

    def _close(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _on_audio(self, indata, frames, time_info, status):
        try:
            self._audio.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass

    def _worker(self):
        while not self._stop.is_set():
            try:
                block = self._audio.get(timeout=0.2)
            except queue.Empty:
                continue
            if self.state != "listening":
                continue
            for frame in self._frames.push(resample(block, self._rate, WHISPER_RATE)):
                if self.trigger.update(self.score(frame), time.monotonic()):
                    self._heard.set()

    # --- control (main thread) ---
    def pause(self):
        with self._lock:
            self._want_listen = False
            if self.state == "listening":
                self._close()
                self.state = "paused"

    def resume(self):
        with self._lock:
            self._want_listen = True
            if self.state == "paused":
                self._drain()
                self._model.reset()   # forget audio from before the pause
                self.trigger.reset()
                self._heard.clear()
                try:
                    self._open()
                except Exception as exc:   # e.g. microphone unplugged
                    self.state, self.error = "error", exc
                    print(f"Wake word stopped: {exc}")

    def _drain(self):
        self._frames.clear()
        while not self._audio.empty():
            self._audio.get_nowait()

    def poll(self):
        """True once after "hey Jarvis" was heard."""
        if self._heard.is_set():
            self._heard.clear()
            return True
        return False

    def close(self):
        self._stop.set()
        with self._lock:
            self._close()
