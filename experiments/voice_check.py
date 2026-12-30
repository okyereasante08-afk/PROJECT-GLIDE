"""Spoken-task check: records like the Jarvis button does (stops when you pause),
then prints the transcript, timings and what the end-of-speech detector measured.

Run:  .venv\\Scripts\\python.exe experiments\\voice_check.py [rounds]
Say a task after "Speak now", e.g. "open YouTube and search for Ghana music".
Nothing is saved; audio stays on the laptop (Whisper runs locally).
"""
import sys
import time

from handsfree import config
from handsfree.speech import Dictation


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    d = Dictation()
    print(f"Loading Whisper '{config.WHISPER_MODEL}'... (mic: {config.MIC_DEVICE})")
    while d.state == "loading":
        time.sleep(0.1)
    if d.state != "ready":
        sys.exit(f"Speech model not available: {d.error}")
    for r in range(rounds):
        input(f"\nRound {r + 1}/{rounds}: press Enter, then speak... ")
        t0 = time.perf_counter()
        d.start(t0, auto_stop=True)
        print("Speak now (stops when you pause)")
        stopped = None
        while True:
            now = time.perf_counter()
            text = d.poll(now)
            if stopped is None and d.state != "recording":
                stopped = now
            if text is not None:
                break
            time.sleep(0.02)
        e = d._ender
        print(f"  recording stopped after {stopped - t0:.1f} s; transcript after "
              f"{now - t0:.1f} s (transcribing {now - stopped:.1f} s)")
        print(f"  detector: threshold {e.threshold}, speech heard {e.speech_s:.2f} s")
        print(f"  heard: {text.strip()!r}")
    d.close()


if __name__ == "__main__":
    main()
