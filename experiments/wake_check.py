"""Check the "hey Jarvis" wake word: scores, detections and CPU use.

Run:  .\\.venv\\Scripts\\python.exe experiments\\wake_check.py [seconds]   (default 30)

Say "hey Jarvis" a few times (and talk normally in between, to see false starts).
Each second prints the highest score heard; "<<< WAKE" marks a detection.
At the end: detections, best score, and the CPU used by the listener.
Nothing is recorded or saved.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handsfree import config  # noqa: E402
from handsfree.wakeword import WakeWord  # noqa: E402


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
    print(f"Loading wake word model '{config.WAKE_MODEL}' (downloads once, a few MB)...")
    wake = WakeWord()
    while wake.state == "loading":
        time.sleep(0.1)
    if wake.state == "error":
        print(f"FAILED: {wake.error}")
        return
    print(f"Listening on '{config.MIC_DEVICE}' for {seconds:g} s, threshold "
          f"{config.WAKE_THRESHOLD}. Say \"hey Jarvis\"...")

    scores = []
    original = wake.score

    def recording_score(frame):           # keep each score for the per-second report
        s = original(frame)
        scores.append(s)
        return s

    wake.score = recording_score
    hits, t0 = 0, time.monotonic()
    cpu0 = time.process_time()
    shown = 0
    try:
        while time.monotonic() - t0 < seconds:
            time.sleep(1.0)
            fired = wake.poll()
            hits += fired
            second = scores[shown:]
            shown = len(scores)
            best = max(second, default=0.0)
            bar = "#" * int(best * 40)
            print(f"{time.monotonic() - t0:5.0f} s  best {best:.2f} {bar}"
                  + ("  <<< WAKE" if fired else ""))
    finally:
        wake.close()
    wall = time.monotonic() - t0
    cpu = time.process_time() - cpu0
    print(f"\nDetections: {hits}   best score: {wake.trigger.best:.2f}   "
          f"frames scored: {len(scores)} (expected ~{wall / 0.08:.0f})")
    print(f"CPU: {cpu:.1f} s in {wall:.0f} s = {100 * cpu / wall:.0f}% of one core "
          "(includes this script)")


if __name__ == "__main__":
    main()
