#!/usr/bin/env python3
"""Keep an RQ3 pipeline running while nobody is watching: (re)start ``run_pipeline.py --set <set>`` whenever it is not
running and the pipeline has not finished. Steps resume from their own progress (DONE markers, checkpoints, finished
episode cells), and run_pipeline already retries each failed step 3 times; this restarts the runner itself, e.g. after
it gave up on a step or was killed.

    setsid nohup python experiments/rq3_depth_controller/scripts/watchdog.py --set next > /dev/null 2>&1 < /dev/null &

Stops when ``events.log`` ends with ``PIPELINE DONE``, or after ``--max-restarts`` restarts that ended in failure
(then the problem needs a person). If the GPU is busy with someone else's job, run_pipeline refuses to start; the
watchdog waits and tries again without counting it as a restart. Log: ``<pipeline dir>/watchdog.log``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

PY = "/home/achowd10/miniconda3/envs/alc/bin/python"


def pipe_dir(step_set: str) -> Path:
    from alc.paths import get_paths

    return get_paths().outputs / "rq3_depth_controller" / ("pipeline" if step_set == "main" else f"pipeline_{step_set}")


def last_event(d: Path) -> str:
    f = d / "events.log"
    lines = f.read_text().splitlines() if f.exists() else []
    return lines[-1] if lines else ""


def last_runner_refused(d: Path) -> bool:
    """Did the last runner start end with run_pipeline's 'GPU already has ... refusing' message?"""
    f = d / "runner.out"
    lines = [l for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    return bool(lines) and "refusing" in lines[-1]


def watchdog_alive(step_set: str) -> bool:
    o = subprocess.run(["pgrep", "-af", f"watchdog.py --set {step_set}"], capture_output=True, text=True).stdout
    return any("python" in l and "bash -c" not in l and str(os.getpid()) != l.split()[0] for l in o.splitlines())


def runner_alive(step_set: str) -> bool:
    from status import runner_alive as alive

    return bool(alive(pipe_dir(step_set)))


def launch(step_set: str, d: Path) -> int:
    """Start a detached runner; return immediately. Its stdout goes to runner.out (appended)."""
    env = {**os.environ, "PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"}
    env.pop("CUDA_VISIBLE_DEVICES", None)
    out = open(d / "runner.out", "a")
    p = subprocess.Popen([PY, str(ROOT / "experiments/rq3_depth_controller/scripts/run_pipeline.py"), "--set", step_set],
                         cwd=str(ROOT), env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    return p.pid


def main(argv: Optional[List[str]] = None, *, sleep=time.sleep, alive=None, start=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True)
    ap.add_argument("--interval", type=float, default=120.0)
    ap.add_argument("--max-restarts", type=int, default=3)
    ap.add_argument("--gpu-wait", type=float, default=600.0, help="wait after a 'GPU busy' refusal")
    ap.add_argument("--after", default=None, help="first wait until this step set's pipeline is DONE (or its runner and "
                                                    "watchdog are gone)")
    a = ap.parse_args(argv)
    d = pipe_dir(a.set)
    d.mkdir(parents=True, exist_ok=True)
    alive = alive or (lambda: runner_alive(a.set))
    start = start or (lambda: launch(a.set, d))

    def log(msg: str) -> None:
        with open(d / "watchdog.log", "a") as f:
            f.write(f"[{dt.datetime.now().isoformat(timespec='seconds')}] {msg}\n")

    restarts = 0
    log(f"watchdog start (pid {os.getpid()}) set={a.set}" + (f", after {a.after}" if a.after else ""))
    if a.after:
        prev = pipe_dir(a.after)
        while not ("PIPELINE DONE" in last_event(prev) or (not runner_alive(a.after) and not watchdog_alive(a.after))):
            sleep(a.interval)
        log(f"{a.after} finished ({last_event(prev)[:120]}); starting {a.set}")
    while True:
        ev = last_event(d)
        if "PIPELINE DONE" in ev:
            log("pipeline done; watchdog exits")
            return 0
        if not alive():
            if last_runner_refused(d):
                log("GPU busy with another job (runner refused to start); waiting")
                with open(d / "runner.out", "a") as f:
                    f.write("[watchdog] waited after refusal\n")  # the same refusal is not read twice
                sleep(a.gpu_wait)
            elif "FAILED" in ev and restarts >= a.max_restarts:
                log(f"giving up after {restarts} restarts; last event: {ev}")
                return 1
            if not alive():
                failed_before = "FAILED" in last_event(d)
                pid = start()
                if failed_before:
                    restarts += 1
                log(f"started runner pid {pid} (restarts after failure: {restarts}); last event was: {ev[:160]}")
                sleep(min(60.0, a.interval))
                continue
        sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
