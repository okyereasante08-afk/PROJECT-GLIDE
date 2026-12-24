"""Tests for Jarvis screenshot downscaling/overlay hiding and the usage log.
Screen grabs are faked with blank images; no real screen is captured."""
import csv

from PIL import Image

from handsfree.jarvis.screen import WDA_EXCLUDEFROMCAPTURE, WDA_NONE, ScreenCapture, shot_size
from handsfree.jarvis.usage_log import UsageLog, cost_usd


def test_shot_size_keeps_aspect_and_never_upscales():
    assert shot_size((1920, 1080), (1280, 800)) == (1280, 720)
    assert shot_size((1920, 1200), (1280, 800)) == (1280, 800)
    assert shot_size((2560, 1600), (1280, 800)) == (1280, 800)
    assert shot_size((1024, 768), (1280, 800)) == (1024, 768)


def test_capture_hides_overlays_only_during_grab():
    events = []

    def grab():
        events.append("grab")
        return Image.new("RGBA", (1920, 1080), (10, 20, 30, 255))

    def set_aff(h, v):
        events.append((h, v))
        return h != 3          # window 3 refuses (e.g. already closed)

    cap = ScreenCapture(overlay_hwnds=lambda: [1, 2, 3], grab=grab, set_affinity=set_aff)
    shot = cap.capture()
    assert events == [(1, WDA_EXCLUDEFROMCAPTURE), (2, WDA_EXCLUDEFROMCAPTURE),
                      (3, WDA_EXCLUDEFROMCAPTURE), "grab", (1, WDA_NONE), (2, WDA_NONE)]
    assert shot.size == (1280, 720) and shot.screen_size == (1920, 1080)
    assert shot.image.mode == "RGB" and shot.png()[:4] == b"\x89PNG"


def test_overlays_restored_even_if_grab_fails():
    events = []

    def grab():
        raise OSError("screen locked")

    cap = ScreenCapture(overlay_hwnds=lambda: [7], grab=grab,
                        set_affinity=lambda h, v: events.append(v) or True)
    try:
        cap.capture()
    except OSError:
        pass
    assert events == [WDA_EXCLUDEFROMCAPTURE, WDA_NONE]


def test_cost():
    prices = {"model-x": (1.0, 5.0)}
    assert cost_usd("ollama", "qwen", 5000, 100, prices) == 0.0
    assert abs(cost_usd("claude", "model-x", 2000, 100, prices) - 0.0025) < 1e-12
    assert cost_usd("claude", "unknown", 2000, 100, prices) is None   # not guessed


def test_usage_log_rows_and_totals(tmp_path):
    t = iter(range(1_800_000_000, 1_800_000_100))
    log = UsageLog(tmp_path, prices={"model-x": (1.0, 5.0)}, clock=lambda: next(t))
    log.start_run("claude", "model-x", task="search KNUST")
    log.step(2000, 100, 3.21, "click at (10, 20)")
    log.step(2100, 50, 2.0, "done: ok")
    summary = log.end_run("done")
    assert summary["steps"] == 2 and summary["input_tokens"] == 4100
    assert summary["cost_usd"] == "0.004850" and summary["task"] == ""   # task not logged
    steps = list(csv.DictReader((tmp_path / "usage.csv").open(encoding="utf-8")))
    runs = list(csv.DictReader((tmp_path / "runs.csv").open(encoding="utf-8")))
    assert [r["step"] for r in steps] == ["1", "2"] and steps[0]["cost_usd"] == "0.002500"
    assert len(runs) == 1 and runs[0]["outcome"] == "done"


def test_unknown_price_leaves_cost_blank(tmp_path):
    log = UsageLog(tmp_path, prices={})
    log.start_run("claude", "some-model")
    assert log.step(1000, 10, 1.0, "click")["cost_usd"] == ""
    assert log.end_run("stopped: head shake")["cost_usd"] == ""
