"""Dictation: speak, and the words are typed into the focused app.

Uses faster-whisper, a CPU-efficient version of OpenAI's Whisper speech-recognition model
(PRETRAINED, third party). Runs fully offline after the model is downloaded once
(~145 MB for "base.en", cached by huggingface_hub in the user's profile).

Flow: start() records from the microphone -> stop() -> transcription runs in a background
thread (a few seconds) -> poll() returns the text once, for the app to type.
Recording also stops by itself after DICTATION_MAX_S.

start(auto_stop=True) is for spoken Jarvis tasks: recording ends by itself when the user
stops talking (EndOfSpeech, a simple loudness-based detector developed for this project).
"""
import threading
import time

import numpy as np

from . import config

WHISPER_RATE = 16000  # Whisper expects 16 kHz mono audio


def resample(audio, rate_in, rate_out=WHISPER_RATE):
    """Linear-interpolation resampling of a 1-D float array (adequate for speech)."""
    audio = np.asarray(audio, dtype=np.float32).ravel()
    if rate_in == rate_out or audio.size == 0:
        return audio
    n_out = int(round(audio.size * rate_out / rate_in))
    t_in = np.arange(audio.size) / rate_in
    t_out = np.arange(n_out) / rate_out
    return np.interp(t_out, t_in, audio).astype(np.float32)


def clean_text(segments_text):
    """Join Whisper segments into one line ready for typing, ending with a space."""
    text = " ".join(s.strip() for s in segments_text if s.strip())
    return (text + " ") if text else ""


class EndOfSpeech:
    """Decides when a spoken command is over, from the loudness (RMS) of audio blocks.

    The first noise_s seconds set the background-noise level. Speech = louder than
    noise_factor x that level (and at least min_rms). Over when, after some speech, it has
    been quiet for silence_s; or when nobody spoke within no_speech_s; or after max_s.
    Starting values, not tuned with users: people who speak slowly or softly may need a
    longer silence_s or a lower min_rms."""

    def __init__(self, silence_s=config.VOICE_SILENCE_S, no_speech_s=config.VOICE_NO_SPEECH_S,
                 max_s=config.VOICE_MAX_S, noise_s=0.3, noise_factor=config.VOICE_NOISE_FACTOR,
                 min_rms=config.VOICE_MIN_RMS, min_speech_s=0.2):
        self.silence_s, self.no_speech_s, self.max_s = silence_s, no_speech_s, max_s
        self.noise_s, self.noise_factor, self.min_rms = noise_s, noise_factor, min_rms
        self.min_speech_s = min_speech_s
        self.t0 = None
        self._noise = []
        self.threshold = None
        self.speech_s = 0.0        # total time judged as speech
        self.quiet_since = None
        self.done = False

    def update(self, rms, t, dt):
        """One audio block: loudness rms, end time t (s), block length dt (s).
        Returns True once the command is over."""
        if self.done:
            return True
        if self.t0 is None:
            self.t0 = t - dt
        elapsed = t - self.t0
        if self.threshold is None:
            self._noise.append(rms)
            if elapsed >= self.noise_s:
                self.threshold = max(self.min_rms,
                                     self.noise_factor * float(np.median(self._noise)))
        elif rms > self.threshold:
            self.speech_s += dt
            self.quiet_since = None
        elif self.quiet_since is None:
            self.quiet_since = t
        spoke = self.speech_s >= self.min_speech_s
        self.done = (elapsed >= self.max_s
                     or (not spoke and elapsed >= self.no_speech_s)
                     or (spoke and self.quiet_since is not None
                         and t - self.quiet_since >= self.silence_s))
        return self.done


class Dictation:
    """States: loading -> ready -> recording -> transcribing -> ready (or error)."""

    def __init__(self, model_name=config.WHISPER_MODEL, max_s=config.DICTATION_MAX_S):
        self.model_name, self.max_s = model_name, max_s
        self._prompt = None   # optional vocabulary hint for the current recording
        self.state, self.error = "loading", None
        self._model = None
        self._chunks, self._stream, self._rate = [], None, None
        self._ender = None
        self._result = None
        self._lock = threading.Lock()
        self.started_at = None
        threading.Thread(target=self._load, daemon=True).start()

    # --- model ---
    def _load(self):
        try:
            from faster_whisper import WhisperModel
            # int8 weights: ~4x less memory than float32 and faster on CPU
            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
            self.state = "ready"
        except Exception as exc:  # e.g. no internet on first run, so no model
            self.state, self.error = "error", exc
            print(f"Dictation unavailable: {exc}")

    def transcribe(self, audio16k, prompt=None):
        """Transcribe 16 kHz float32 audio. Returns text (may be empty).
        prompt: example text in the expected style/vocabulary (Whisper's initial_prompt);
        it makes words in it more likely when the audio is unclear."""
        segments, _ = self._model.transcribe(audio16k, language="en", beam_size=1,
                                             vad_filter=True,  # skip silent parts
                                             initial_prompt=prompt)
        return clean_text(s.text for s in segments)

    # --- recording ---
    def start(self, now, auto_stop=False, prompt=None):
        """auto_stop: end the recording when the user stops talking (EndOfSpeech).
        prompt: vocabulary hint for this recording (see transcribe)."""
        if self.state != "ready":
            return False
        self._prompt = prompt
        import sounddevice as sd
        self._chunks = []
        self._ender = EndOfSpeech() if auto_stop else None
        dev = config.MIC_DEVICE   # None = Windows default input
        self._rate = int(sd.query_devices(dev, kind="input")["default_samplerate"])
        self._stream = sd.InputStream(samplerate=self._rate, channels=1, dtype="float32",
                                      callback=self._on_audio, device=dev)
        self._stream.start()
        self.state, self.started_at = "recording", now
        return True

    def _on_audio(self, indata, frames, time_info, status):
        block = indata[:, 0].copy()
        self._chunks.append(block)
        if self._ender is not None and block.size:
            rms = float(np.sqrt(np.mean(block * block)))
            self._ender.update(rms, time.monotonic(), block.size / self._rate)

    def stop(self):
        """Stop recording and transcribe in the background."""
        if self.state != "recording":
            return
        self._stream.stop()
        self._stream.close()
        self._stream = None
        audio = np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)
        self.state = "transcribing"
        threading.Thread(target=self._transcribe_bg, args=(audio, self._rate, self._prompt),
                         daemon=True).start()

    def _transcribe_bg(self, audio, rate, prompt=None):
        try:
            text = self.transcribe(resample(audio, rate), prompt) if audio.size else ""
        except Exception as exc:
            print(f"Transcription failed: {exc}")
            text = ""
        with self._lock:
            self._result = text
        self.state = "ready"

    def poll(self, now):
        """Call every frame. Returns finished text once (or None); enforces max length."""
        if self.state == "recording" and now - self.started_at > self.max_s:
            print("Dictation: maximum length reached, stopping.")
            self.stop()
        elif self.state == "recording" and self._ender is not None and self._ender.done:
            self.stop()
        with self._lock:
            text, self._result = self._result, None
        return text

    def close(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
