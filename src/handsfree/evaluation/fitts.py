"""Fitts'-law pointing measures (standard methods, not developed in this project).

The pointing test follows the multi-directional tapping task of ISO 9241-9 / ISO/TR
9241-411 as described by Soukoreff & MacKenzie (2004, Int. J. Human-Computer Studies
61:751-789): targets of width W on a ring of diameter A (the amplitude), selected in an
order that crosses the ring each time.

Per block (one A, W pair):
    ID   = log2(A / W + 1)                  nominal index of difficulty, bits
    dx   = signed end-point error along the task axis (from the previous target centre to
           this target centre), positive = overshoot
    Ae   = mean actual movement distance along the task axis (previous click -> click)
    We   = 4.133 * SD(dx)                   effective width (covers 96 % of the clicks)
    IDe  = log2(Ae / We + 1)                effective index of difficulty, bits
    TP   = IDe / mean movement time         throughput, bits/s
Session throughput = mean of the block throughputs.

Pure functions only: the Tk window is in pointing_test.py.
"""
import math
import statistics
from dataclasses import dataclass

WE_FACTOR = 4.133   # sqrt(2 * pi * e): We from the SD of end points


def ring_targets(n, amplitude, cx, cy):
    """Centres of n targets evenly on a circle of diameter `amplitude`, first at the top."""
    r = amplitude / 2
    return [(cx + r * math.sin(2 * math.pi * i / n), cy - r * math.cos(2 * math.pi * i / n))
            for i in range(n)]


def selection_order(n):
    """Target indices for one block: n + 1 selections, each across the ring from the last
    (n odd). The first selection only starts the block and is not timed."""
    if n < 3 or n % 2 == 0:
        raise ValueError("use an odd number of targets (at least 3)")
    step = (n + 1) // 2
    return [(k * step) % n for k in range(n + 1)]


def nominal_id(amplitude, width):
    return math.log2(amplitude / width + 1)


@dataclass
class Trial:
    """One timed selection. Points are screen pixels; times in seconds."""
    start_target: tuple     # centre of the previous target
    target: tuple           # centre of this target
    width: float
    start_click: tuple      # where the previous selection was made
    click: tuple            # where this selection was made (None = timed out)
    movement_s: float       # previous selection -> this selection

    @property
    def timed_out(self):
        return self.click is None

    @property
    def hit(self):
        return (not self.timed_out
                and math.dist(self.click, self.target) <= self.width / 2)

    def axis(self):
        """Unit vector of the task axis (previous target -> this target)."""
        dx, dy = self.target[0] - self.start_target[0], self.target[1] - self.start_target[1]
        d = math.hypot(dx, dy) or 1.0
        return dx / d, dy / d

    def endpoint_error(self):
        """dx: signed distance of the click from the target centre along the task axis."""
        ux, uy = self.axis()
        return (self.click[0] - self.target[0]) * ux + (self.click[1] - self.target[1]) * uy

    def actual_amplitude(self):
        """Distance moved along the task axis, previous click -> this click."""
        ux, uy = self.axis()
        return ((self.click[0] - self.start_click[0]) * ux
                + (self.click[1] - self.start_click[1]) * uy)


@dataclass
class BlockResult:
    amplitude: float
    width: float
    trials: int
    errors: int             # misses + time-outs
    timeouts: int
    movement_s: float       # mean, selections that did not time out
    id: float
    effective_width: float
    effective_id: float
    throughput: float       # bits/s

    @property
    def error_rate(self):
        return self.errors / self.trials if self.trials else 0.0


def block_result(amplitude, width, trials):
    """Fitts measures for one block. Time-outs count as errors but are left out of the
    movement time and the effective width (they have no end point)."""
    done = [t for t in trials if not t.timed_out]
    errors = sum(not t.hit for t in trials)
    timeouts = sum(t.timed_out for t in trials)
    nan = float("nan")
    if len(done) < 2:
        return BlockResult(amplitude, width, len(trials), errors, timeouts,
                           done[0].movement_s if done else nan, nominal_id(amplitude, width),
                           nan, nan, nan)
    mt = statistics.fmean(t.movement_s for t in done)
    we = WE_FACTOR * statistics.stdev(t.endpoint_error() for t in done)
    ae = statistics.fmean(t.actual_amplitude() for t in done)
    ide = math.log2(ae / we + 1) if we > 0 else nan
    return BlockResult(amplitude, width, len(trials), errors, timeouts, mt,
                       nominal_id(amplitude, width), we, ide, ide / mt if mt > 0 else nan)


def session_throughput(blocks):
    """Mean of the block throughputs (blocks without one are skipped)."""
    tps = [b.throughput for b in blocks if not math.isnan(b.throughput)]
    return statistics.fmean(tps) if tps else float("nan")


def hold_still(samples, window_s=0.5):
    """Cursor steadiness while the user holds still. samples: [(t, x, y)].
    Returns (jitter_px, drift_px):
      jitter = RMS distance from a moving average over `window_s` (fast shake)
      drift  = largest distance of that moving average from its start (slow wander)."""
    if len(samples) < 3:
        return float("nan"), float("nan")
    smooth = []
    j = 0
    for i, (t, _, _) in enumerate(samples):
        while samples[j][0] < t - window_s / 2:
            j += 1
        k = i
        while k + 1 < len(samples) and samples[k + 1][0] <= t + window_s / 2:
            k += 1
        xs = [s[1] for s in samples[j:k + 1]]
        ys = [s[2] for s in samples[j:k + 1]]
        smooth.append((statistics.fmean(xs), statistics.fmean(ys)))
    jitter = math.sqrt(statistics.fmean(
        (x - sx) ** 2 + (y - sy) ** 2 for (_, x, y), (sx, sy) in zip(samples, smooth)))
    drift = max(math.dist(p, smooth[0]) for p in smooth)
    return jitter, drift
