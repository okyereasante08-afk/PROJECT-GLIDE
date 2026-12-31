"""Pointing test (Phase 4): a full-screen ring of targets to select with head control.

Developed for this project; the task and measures are the standard ISO 9241-9
multi-directional tapping test (see fitts.py).

How to run (two terminals):
    1. .venv\\Scripts\\python.exe -m handsfree.app          (head control + dwell on)
    2. .venv\\Scripts\\python.exe -m handsfree.evaluation.pointing_test --participant P00 --condition absolute-dwell0.7

Session:
    hold-still check (5 s) -> blocks of targets (each amplitude x width, random order,
    rest screen between) -> hold-still check again (fatigue) -> results on screen.
In each block: select the highlighted target to start, then each new highlighted target
as quickly and accurately as you can. Any click ends a trial (a miss counts as an error);
a target not selected within --timeout seconds is skipped and counted as an error.
Esc (helper) ends the session early; what was done so far is saved.

Saved in data/pointing/ (git-ignored): <stamp>_<participant>_<condition>_trials.csv,
_path.csv (cursor position ~30-60 times a second; Windows timer resolution limits it)
and _summary.json (settings, per-block results).
Movement time includes the dwell time when clicking by dwell.
"""
import argparse
import csv
import ctypes
import json
import math
import random
import time
import tkinter as tk
from dataclasses import asdict
from datetime import datetime

from handsfree import config   # importing handsfree makes the process DPI aware
from handsfree.evaluation.fitts import (Trial, block_result, hold_still, ring_targets,
                                        selection_order, session_throughput)

OUT_DIR = config.PROJECT_ROOT / "data" / "pointing"
BG, IDLE, ACTIVE, HIT, MISS, TEXT = "#1b1d22", "#4a4f5a", "#1e90ff", "#2ecc71", "#e74c3c", "#e8e8e8"
SAMPLE_MS = 16
BUTTON_R = 70          # start / next buttons
HOLD_R = 45


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def cursor_pos():
    p = _Point()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(p))
    return p.x, p.y


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--participant", default="P00")
    a.add_argument("--condition", default=config.CURSOR_MODE,
                   help="free label, e.g. absolute-dwell0.7 or joystick-dwell1.0")
    a.add_argument("--amplitudes", type=int, nargs="+", default=[400, 700])
    a.add_argument("--widths", type=int, nargs="+", default=[50, 100])
    a.add_argument("--targets", type=int, default=13, help="per ring (odd)")
    a.add_argument("--timeout", type=float, default=15.0, help="s per target")
    a.add_argument("--hold", type=float, default=5.0, help="hold-still check, s (0 = skip)")
    a.add_argument("--seed", type=int, default=None, help="block order (default: random)")
    a.add_argument("--practice", action="store_true",
                   help="one short block, nothing saved")
    return a.parse_args(argv)


class PointingTest:
    def __init__(self, args):
        self.args = args
        if args.practice:
            args.amplitudes, args.widths, args.targets, args.hold = [550], [80], 9, 0
        self.seed = args.seed if args.seed is not None else random.randrange(10 ** 6)
        self.blocks = [(a, w) for a in args.amplitudes for w in args.widths]
        random.Random(self.seed).shuffle(self.blocks)

        self.root = tk.Tk()
        self.root.title("VisioGlide pointing test")
        self.root.attributes("-fullscreen", True)
        self.root.attributes("-topmost", True)
        self.canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.root.update()
        self.w, self.h = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.cx, self.cy = self.w / 2, self.h / 2
        self.canvas.bind("<ButtonPress-1>", self._click)
        self.root.bind("<Escape>", lambda e: self.finish(early=True))
        self.root.protocol("WM_DELETE_WINDOW", lambda: self.finish(early=True))

        self.t0 = time.perf_counter()
        self.phase, self.block_no, self.trial_no = "intro", 0, 0
        self.path = []                 # (t, x, y, phase, block, trial)
        self.rows = []                 # trial rows for the CSV
        self.results = []              # BlockResult per finished block
        self.holds = {}                # name -> (jitter, drift)
        self._hold_buf = None
        self._on_click = None
        self._timeout_id = None
        self._done = False
        self._sample()

    # ----- basics -----
    def now(self):
        return time.perf_counter() - self.t0

    def pointer(self):
        x, y = cursor_pos()
        return x - self.root.winfo_rootx(), y - self.root.winfo_rooty()

    def _sample(self):
        if self._done:
            return
        t, (x, y) = self.now(), self.pointer()
        self.path.append((round(t, 4), x, y, self.phase, self.block_no, self.trial_no))
        if self._hold_buf is not None:
            self._hold_buf.append((t, x, y))
        self.root.after(SAMPLE_MS, self._sample)

    def _click(self, event):
        if self._on_click:
            self._on_click((event.x, event.y))

    def clear(self, status=""):
        self.canvas.delete("all")
        if status:
            self.canvas.create_text(24, 20, text=status, fill=IDLE, anchor="nw",
                                    font=("Segoe UI", 14))
        self.canvas.create_text(self.w - 24, 20, text="Esc = end (helper)", fill=IDLE,
                                anchor="ne", font=("Segoe UI", 11))

    def circle(self, x, y, r, **kw):
        return self.canvas.create_oval(x - r, y - r, x + r, y + r, **kw)

    def message(self, text, y_offset=-170):
        self.canvas.create_text(self.cx, self.cy + y_offset, text=text, fill=TEXT,
                                font=("Segoe UI", 22), justify="center", width=self.w * 0.7)

    def button(self, text, label, then):
        """Instructions + a big round button in the middle; selecting it runs `then`."""
        self.clear(self.status())
        self.message(text)
        self.circle(self.cx, self.cy, BUTTON_R, fill=ACTIVE, outline="")
        self.canvas.create_text(self.cx, self.cy, text=label, fill="white",
                                font=("Segoe UI", 18, "bold"))

        def on(p):
            if math.dist(p, (self.cx, self.cy)) <= BUTTON_R:
                self._on_click = None
                then()
        self._on_click = on

    def status(self):
        if self.args.practice:
            return "PRACTICE (not saved)"
        return f"{self.args.participant} | {self.args.condition}"

    # ----- session -----
    def start(self):
        n = len(self.blocks) * self.args.targets
        self.button("Pointing test\n\nSelect each blue target as quickly and accurately as "
                    f"you can.\n{len(self.blocks)} blocks, {n} targets, rests in between.\n\n"
                    "Select START when ready.", "START",
                    lambda: self.hold("start", lambda: self.run_block(0)))
        self.root.mainloop()

    def hold(self, name, then):
        if self.args.hold <= 0:
            then()
            return
        self.phase = f"hold_{name}"
        self.clear(self.status())
        self.message("Hold-still check\n\nSelect the circle, then keep your head as still as "
                     f"you can for {self.args.hold:g} seconds.")
        self.circle(self.cx, self.cy, HOLD_R, outline=ACTIVE, width=3)
        self.canvas.create_line(self.cx - 15, self.cy, self.cx + 15, self.cy, fill=TEXT)
        self.canvas.create_line(self.cx, self.cy - 15, self.cx, self.cy + 15, fill=TEXT)
        count = self.canvas.create_text(self.cx, self.cy + 110, text="", fill=TEXT,
                                        font=("Segoe UI", 28, "bold"))

        def begin(p):
            if math.dist(p, (self.cx, self.cy)) > HOLD_R:
                return
            self._on_click = lambda p: None          # dwell clicks while holding: ignored
            self._hold_buf = []
            end = self.now() + self.args.hold

            def tick():
                left = end - self.now()
                if left > 0:
                    self.canvas.itemconfigure(count, text=f"{math.ceil(left)}")
                    self.root.after(100, tick)
                    return
                self.holds[name] = hold_still(self._hold_buf)
                self._hold_buf = None
                self.phase = "between"
                then()
            tick()
        self._on_click = begin

    def run_block(self, i):
        if i >= len(self.blocks):
            self.hold("end", self.finish)
            return
        amp, width = self.blocks[i]
        n = self.args.targets
        self.block_no, self.trial_no, self.phase = i + 1, 0, "block_start"
        pts = ring_targets(n, amp, self.cx, self.cy)
        order = selection_order(n)
        trials = []
        self.clear(f"{self.status()} | block {i + 1}/{len(self.blocks)}")
        ids = [self.circle(x, y, width / 2, outline=IDLE, width=2) for x, y in pts]
        info = self.canvas.create_text(self.cx, self.cy, text="Select the blue target to start",
                                       fill=TEXT, font=("Segoe UI", 16))
        state = {"k": 0, "t": None, "click": None}

        def highlight(k):
            for j, oid in enumerate(ids):
                self.canvas.itemconfigure(oid, fill=ACTIVE if j == order[k] else "",
                                          outline=ACTIVE if j == order[k] else IDLE)

        def flash(oid, colour):
            self.canvas.itemconfigure(oid, outline=colour, width=4)
            self.root.after(150, lambda: self.canvas.itemconfigure(oid, outline=IDLE, width=2))

        def advance(click, now):
            k = state["k"]
            trial = Trial(pts[order[k - 1]], pts[order[k]], width, state["click"], click,
                          now - state["t"])
            trials.append(trial)
            self.rows.append(self._row(i, amp, width, k, trial))
            if click is not None:
                flash(ids[order[k]], HIT if trial.hit else MISS)
                if not trial.hit:
                    m = self.circle(click[0], click[1], 6, fill=MISS, outline="")
                    self.root.after(300, lambda: self.canvas.delete(m))
            state["t"], state["click"] = now, click if click is not None else self.pointer()
            state["k"] = k + 1
            if state["k"] > n:
                self._cancel_timeout()
                self._on_click = None
                self.results.append(block_result(amp, width, trials))
                self.phase = "rest"
                if i + 1 < len(self.blocks):
                    self.button(f"Block {i + 1} of {len(self.blocks)} done.\n\nRest as long "
                                "as you need, then select NEXT.", "NEXT",
                                lambda: self.run_block(i + 1))
                else:
                    self.run_block(i + 1)
                return
            self.trial_no = state["k"]
            highlight(state["k"])
            self._arm_timeout(lambda: advance(None, self.now()))

        def on(p):
            now = self.now()
            if state["k"] == 0:                       # start target: must be hit
                if math.dist(p, pts[order[0]]) <= width / 2:
                    self.canvas.delete(info)
                    self.phase = "block"
                    state.update(k=1, t=now, click=p)
                    self.trial_no = 1
                    highlight(1)
                    self._arm_timeout(lambda: advance(None, self.now()))
                return
            self._cancel_timeout()
            advance(p, now)

        highlight(0)
        self._on_click = on

    def _arm_timeout(self, fn):
        self._cancel_timeout()
        self._timeout_id = self.root.after(int(self.args.timeout * 1000), fn)

    def _cancel_timeout(self):
        if self._timeout_id is not None:
            self.root.after_cancel(self._timeout_id)
            self._timeout_id = None

    def _row(self, block, amp, width, k, t):
        r = lambda v: None if v is None else round(v, 1)
        click = t.click or (None, None)
        return dict(participant=self.args.participant, condition=self.args.condition,
                    block=block + 1, amplitude=amp, width=width, trial=k,
                    target_x=round(t.target[0], 1), target_y=round(t.target[1], 1),
                    from_x=round(t.start_target[0], 1), from_y=round(t.start_target[1], 1),
                    start_click_x=r(t.start_click[0]), start_click_y=r(t.start_click[1]),
                    click_x=r(click[0]), click_y=r(click[1]),
                    movement_s=round(t.movement_s, 4),
                    hit=int(t.hit), timed_out=int(t.timed_out),
                    endpoint_error_px=None if t.timed_out else round(t.endpoint_error(), 1))

    # ----- results -----
    def summary_lines(self):
        lines = []
        for b in self.results:
            lines.append(f"A {b.amplitude:>4.0f}  W {b.width:>3.0f}  ID {b.id:.2f}  "
                         f"MT {b.movement_s:5.2f} s  errors {b.errors}/{b.trials}  "
                         f"TP {b.throughput:.2f} bits/s")
        if self.results:
            errs = sum(b.errors for b in self.results)
            n = sum(b.trials for b in self.results)
            lines.append(f"Throughput {session_throughput(self.results):.2f} bits/s, "
                         f"errors {errs}/{n} ({100 * errs / n:.0f} %)")
        for name, (j, d) in self.holds.items():
            lines.append(f"Hold still ({name}): jitter {j:.1f} px, drift {d:.1f} px")
        return lines

    def save(self, early):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        safe = lambda s: "".join(c if c.isalnum() or c in "-_." else "_" for c in s)
        base = OUT_DIR / f"{stamp}_{safe(self.args.participant)}_{safe(self.args.condition)}"
        if self.rows:
            with open(f"{base}_trials.csv", "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(self.rows[0]))
                wr.writeheader()
                wr.writerows(self.rows)
        with open(f"{base}_path.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["t", "x", "y", "phase", "block", "trial"])
            wr.writerows(self.path)
        summary = dict(
            participant=self.args.participant, condition=self.args.condition,
            date=datetime.now().isoformat(timespec="seconds"), ended_early=early,
            screen_px=[self.w, self.h], targets_per_ring=self.args.targets,
            timeout_s=self.args.timeout, hold_s=self.args.hold, seed=self.seed,
            block_order=self.blocks,
            # config.py values when the test started; the app may have been changed with
            # hotkeys, so the condition label is the record of what was actually used.
            config_file=dict(cursor_mode=config.CURSOR_MODE, dwell_time_s=config.DWELL_TIME_S,
                             dwell_radius_px=config.DWELL_RADIUS_PX,
                             attract_strength=config.ATTRACT_STRENGTH),
            blocks=[dict(asdict(b), error_rate=b.error_rate) for b in self.results],
            throughput=session_throughput(self.results),
            hold_still={k: dict(jitter_px=j, drift_px=d) for k, (j, d) in self.holds.items()})
        with open(f"{base}_summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)
        return base

    def finish(self, early=False):
        if self._done:
            return
        self._cancel_timeout()
        self._on_click = None
        self._done = True
        lines = self.summary_lines() or ["No blocks finished."]
        where = "practice: nothing saved"
        if not self.args.practice:
            where = f"saved: {self.save(early)}_*"
        print("\n".join(["Pointing test " + ("ended early" if early else "finished"),
                         *lines, where]))
        if early:
            self.root.destroy()
            return
        self.clear(self.status())
        self.canvas.create_text(self.cx, self.cy, text="Finished\n\n" + "\n".join(lines)
                                + "\n\nPress Esc to close.", fill=TEXT, justify="center",
                                font=("Consolas", 16))
        self.root.bind("<Escape>", lambda e: self.root.destroy())


def main(argv=None):
    PointingTest(parse_args(argv)).start()


if __name__ == "__main__":
    main()
