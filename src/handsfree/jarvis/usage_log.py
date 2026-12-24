"""Per-step token and cost log for Jarvis (CSV files you can open in Excel or Pandas).

  usage.csv  one row per model call: run, step, backend, model, tokens in/out, seconds,
             action taken, estimated cost
  runs.csv   one row per task: backend, model, steps, total tokens, cost, how it ended

Costs are estimates from config.JARVIS_PRICES_USD_PER_MTOK; local Ollama models cost 0.
When a model has no listed price the cost column is left blank rather than guessed.
The task text is not logged (it may be personal); set log_task=True for test sessions.
"""
import csv
import time
from pathlib import Path

from .. import config

STEP_FIELDS = ["time", "run_id", "step", "backend", "model", "input_tokens",
               "output_tokens", "model_s", "action", "cost_usd"]
RUN_FIELDS = ["run_id", "started", "backend", "model", "steps", "input_tokens",
              "output_tokens", "cost_usd", "outcome", "task"]


def cost_usd(backend, model, input_tokens, output_tokens,
             prices=config.JARVIS_PRICES_USD_PER_MTOK):
    """Estimated cost, or None if the price is unknown."""
    if backend in config.JARVIS_FREE_BACKENDS:
        return 0.0
    price = prices.get(model)
    if price is None or input_tokens is None or output_tokens is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1e6


def _append(path, fields, row):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


class UsageLog:
    def __init__(self, folder=config.JARVIS_LOG_DIR, prices=config.JARVIS_PRICES_USD_PER_MTOK,
                 clock=time.time, log_task=False):
        self.folder, self.prices, self.clock = Path(folder), prices, clock
        self.log_task = log_task
        self.run = None

    def start_run(self, backend, model, task=""):
        t = self.clock()
        self.run = {"run_id": time.strftime("%Y%m%d-%H%M%S", time.localtime(t)),
                    "started": round(t, 3), "backend": backend, "model": model, "steps": 0,
                    "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
                    "outcome": "", "task": task if self.log_task else ""}
        return self.run["run_id"]

    def step(self, input_tokens, output_tokens, model_s, action, model=None):
        """Record one model call. Token counts may be None if the backend gave none.
        model: the model that answered, if not the run's main model (fallback)."""
        r = self.run
        r["steps"] += 1
        model = model or r["model"]
        cost = cost_usd(r["backend"], model, input_tokens, output_tokens, self.prices)
        r["input_tokens"] += input_tokens or 0
        r["output_tokens"] += output_tokens or 0
        if cost is None or r["cost_usd"] is None:
            r["cost_usd"] = None
        else:
            r["cost_usd"] += cost
        row = {"time": round(self.clock(), 3), "run_id": r["run_id"], "step": r["steps"],
               "backend": r["backend"], "model": model, "input_tokens": input_tokens,
               "output_tokens": output_tokens, "model_s": round(model_s, 2),
               "action": action, "cost_usd": "" if cost is None else f"{cost:.6f}"}
        _append(self.folder / "usage.csv", STEP_FIELDS, row)
        return row

    def end_run(self, outcome):
        r = dict(self.run, outcome=outcome)
        r["cost_usd"] = "" if r["cost_usd"] is None else f"{r['cost_usd']:.6f}"
        _append(self.folder / "runs.csv", RUN_FIELDS, r)
        self.run = None
        return r
