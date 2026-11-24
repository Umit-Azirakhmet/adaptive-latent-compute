#!/usr/bin/env python3
"""Status of a launch_runs.py queue. Read-only (no GPU, no model; safe to run at any time).

    python experiments/rq2_2_ouro_grpo_rltt/scripts/status_runs.py            # once
    python experiments/rq2_2_ouro_grpo_rltt/scripts/status_runs.py --watch 60 # refresh every 60 s (Ctrl+C stops watching only)
    python .../status_runs.py --launch <launch dir>                           # an older launch (default: the latest)

Per run: finished / running / waiting / failed / stopped, step, last training metrics, validation table, time left.
Time left is an estimate: measured step times of the current phase, later phases scaled with
``results/eta_estimate.json``, plus the remaining validations.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import launch_runs as lr  # noqa: E402  (same study)
from alc.paths import get_paths  # noqa: E402
from alc.rl.config import load_config  # noqa: E402

ETA = ROOT / "experiments" / lr.STUDY / "results" / "eta_estimate.json"
QUIET_MIN = 45  # a validation (~20 min) plus a long step (~14 min) is still normal
BAD = ("Traceback (most recent call last)", "OutOfMemoryError", "CUDA out of memory", "Killed")


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    """Rows of a JSONL file; a half-written last line (run in progress) is skipped."""
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def processes() -> List[Tuple[int, str]]:
    """(pid, command line) of every Python process we can read (not shells that merely mention a command)."""
    out = []
    for d in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            continue
        if cmd and Path(cmd.split()[0]).name.startswith("python"):
            out.append((int(d.name), cmd))
    return out


def supervisor_pid(launch: Path, procs) -> Optional[int]:
    return next((p for p, c in procs if f"--supervise {launch}" in c), None)


def run_pid(launch: Path, cfg_path: str, procs) -> Optional[int]:
    return next((p for p, c in procs if f"{launch}/code/" in c and f"--config {cfg_path} " in c + " "
                 and "--supervise" not in c), None)


def overrides(args) -> Dict[str, Any]:
    import yaml

    over = {k: yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    if args.steps is not None:
        over["steps"] = args.steps
    return over


def val_steps(cfg) -> List[int]:
    if not cfg.val_every:
        return []
    s = set(range(cfg.val_every, cfg.steps + 1, cfg.val_every)) | {cfg.steps}
    return sorted(s | ({0} if cfg.val_at_start else set()))


def phase_of(cfg, step: int) -> int:
    ph = cfg.curriculum["phases"]
    return next((i for i, p in enumerate(ph) if step / cfg.steps < float(p["until"])), len(ph) - 1)


def time_left(cfg, train: List[Dict], val: List[Dict], est: Optional[Dict]) -> Optional[float]:
    """Seconds left, or None if nothing is known (``est`` = this env's entry of eta_estimate.json, Ouro only)."""
    mid = [(p["step_s_low"] + p["step_s_high"]) / 2 for p in est["phases"]] if est else None
    by: Dict[int, List[float]] = {}
    for r in train:
        by.setdefault(int(r["phase"]), []).append(float(r["step_s"]))
    meas = {k: sum(v) / len(v) for k, v in by.items()}
    if not meas and not mid:
        return None
    done, tot = (int(train[-1]["step"]) if train else 0), 0.0
    for s in range(done, cfg.steps):
        k = phase_of(cfg, s)
        if k in meas:
            tot += meas[k]
        else:
            ref = max(meas) if meas else None
            if ref is None:
                tot += mid[k]
            else:
                tot += meas[ref] * (mid[k] / mid[ref] if mid else 1.0)
    seen = {int(v["step"]) for v in val}
    vt = [v["val_time_s"] + v.get("loop/readout_s", 0.0) for v in val if "val_time_s" in v]
    each = sum(vt) / len(vt) if vt else (est["val_s_each"] if est else 0.0)
    return tot + each * sum(1 for s in val_steps(cfg) if s not in seen)


def fmt(sec: Optional[float]) -> str:
    return "unknown" if sec is None else (f"{sec / 3600:.1f} h" if sec >= 3600 else f"{sec / 60:.0f} min")


def warnings(train: List[Dict], log_text: str, quiet_min: Optional[float], running: bool) -> List[str]:
    w = []
    if train:
        r = train[-1]
        bad = [k for k in ("update/grad_norm", "update/pg_loss", "update/kl", "update/entropy") if not math.isfinite(r.get(k, 0.0))]
        if bad:
            w.append(f"non-finite values at step {r['step']}: {', '.join(bad)}")
        if r.get("grpo/zero_var_frac", 0.0) >= 1.0:
            w.append(f"every group was dropped at step {r['step']} (no update)")
        if r.get("train/valid_format_rate", 1.0) < 0.9:
            w.append(f"valid-format rate is {r['train/valid_format_rate']:.2f} at step {r['step']}")
    if running and quiet_min is not None and quiet_min > QUIET_MIN:
        w.append(f"no log output for {quiet_min:.0f} min (expected at most ~{QUIET_MIN})")
    hit = [b for b in BAD if b in log_text]
    if hit:
        w.append("log contains: " + ", ".join(hit) + " (possibly from an earlier, retried attempt)")
    return w


def run_status(name: str, args, launch: Path, procs, sup: Optional[int], est_all: Dict, now: float) -> Dict[str, Any]:
    _, _, path, extra = lr.entry(name)
    cfg = load_config(path, {**overrides(args), **dict(kv.split("=", 1) for kv in extra)})
    rid, out, root = lr.run_info(name, args.seed)
    train, val = read_jsonl(out / "train_log.jsonl"), read_jsonl(out / "val_log.jsonl")
    log = launch / f"{rid}.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    res = json.loads((launch / "result.json").read_text()) if (launch / "result.json").exists() else {}
    pid = run_pid(launch, path, procs)
    if (out / "summary.json").exists():
        state = "FINISHED"
    elif pid:
        state = "RUNNING"
    elif res.get(name):
        state = "FAILED"
    elif sup and not log.exists():
        state = "WAITING"
    elif sup:
        state = "BETWEEN ATTEMPTS / FAILED"
    else:
        state = "STOPPED" if train or log.exists() else "NOT STARTED"
    files = [f for f in (log, out / "train_log.jsonl", out / "val_log.jsonl") if f.exists()]
    quiet = (now - max(f.stat().st_mtime for f in files)) / 60 if files else None
    est = est_all.get(cfg.env) if "ouro" in cfg.init_policy else None
    left = 0.0 if state == "FINISHED" else time_left(cfg, train, val, est)
    return {"name": name, "run_id": rid, "state": state, "pid": pid, "steps": cfg.steps, "train": train, "val": val, "left": left,
            "quiet": quiet, "log": log, "ckpt": lr.latest_checkpoint(root, rid), "tail": text.strip().splitlines()[-6:],
            "warn": warnings(train, text, quiet, state == "RUNNING"), "n_val": len(val_steps(cfg)), "out": out, "root": root}


def show(r: Dict[str, Any]) -> str:
    n = int(r["train"][-1]["step"]) if r["train"] else 0
    bar = "#" * int(20 * n / r["steps"]) + "." * (20 - int(20 * n / r["steps"]))
    L = [f"{r['name']:<20} {r['state']:<10} [{bar}] step {n}/{r['steps']}   validations {len(r['val'])}/{r['n_val']}"
         + (f"   pid {r['pid']}" if r["pid"] else "")]
    if r["state"] not in ("FINISHED", "FAILED", "STOPPED"):
        L.append(f"    time left for this run: {fmt(r['left'])} (estimate)"
                 + (f"; last log output {r['quiet']:.0f} min ago" if r["quiet"] is not None else ""))
    if r["state"] == "RUNNING" and not r["train"]:
        L.append("    loading the model or in the step-0 validation (about 20 min for Ouro, no output)"
                 if not r["val"] else "    step-0 validation done, first training step in progress")
    for t in r["train"][-3:]:
        L.append(f"    step {t['step']:>3}: success {t.get('train/success_rate', 0):.2f}  reward {t.get('train/reward_mean', 0):+.2f}  "
                 f"grad {t.get('update/grad_norm', 0):.2f}  KL {t.get('update/kl', 0):.4f}  entropy {t.get('update/entropy', 0):.3f}  "
                 f"dropped groups {t.get('grpo/zero_var_frac', 0):.0%}  {t['step_s'] / 60:.1f} min  mem {t.get('gpu_mem_peak_gb', 0):.0f} GB")
    pr = [t for t in r["train"] if "update/gradfrac_loop1" in t]
    if pr:
        L.append(f"    gradient share by loop (step {pr[-1]['step']}): " + "  ".join(
            f"L{k} {pr[-1][f'update/gradfrac_loop{k}']:.0%}" for k in range(1, 5) if f"update/gradfrac_loop{k}" in pr[-1]))
    for v in r["val"]:
        d = "  ".join(f"{k.split('/')[1]} {x:.0%}" for k, x in v.items() if k.startswith("success_rate/"))
        L.append(f"    val @ step {int(v['step']):>3}: {v['success_rate']:.1%}  ({d})")
    if r["state"] == "FINISHED":
        L.append(f"    adapter: {r['root'] / r['run_id']}")
    elif r["ckpt"]:
        L.append(f"    last checkpoint: {r['ckpt']}")
    L += [f"    WARNING: {w}" for w in r["warn"]]
    if r["state"] in ("FAILED", "STOPPED", "BETWEEN ATTEMPTS / FAILED") and r["tail"]:
        L += [f"    last lines of {r['log']}:"] + [f"      | {x[:150]}" for x in r["tail"]]
    return "\n".join(L)


def report(launch: Path) -> str:
    args = lr.parser().parse_args(json.loads((launch / "launch.json").read_text())["argv"])
    procs, now = processes(), time.time()
    sup = supervisor_pid(launch, procs)
    est = json.loads(ETA.read_text())["envs"] if ETA.exists() else {}
    runs = [run_status(n, args, launch, procs, sup, est, now) for n in args.runs]
    done = all(r["state"] == "FINISHED" for r in runs)
    q = "ALL FINISHED" if done else (f"queue RUNNING (supervisor pid {sup}; stop everything: kill -- -{sup})" if sup
                                     else "queue NOT RUNNING (rerun the launch command to resume)")
    L = [f"{dt.datetime.now():%a %F %T}   launch {launch.name}   {q}"]
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20).stdout.strip()
        L.append(f"GPU: {g}")
    except (OSError, subprocess.SubprocessError):
        pass
    if sup and not done:
        known = [r["left"] for r in runs if r["left"] is not None]
        unk = [r["name"] for r in runs if r["left"] is None]
        end = dt.datetime.now() + dt.timedelta(seconds=sum(known))
        L.append(f"time left: {fmt(sum(known))} -> about {end:%a %H:%M} (estimate, GPU not shared"
                 + (f"; excludes {', '.join(unk)}, not measured yet)" if unk else ")"))
    return "\n".join(L + [""] + ["\n".join([show(r), ""]) for r in runs])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--launch", default=None, help="launch directory (default: the latest)")
    ap.add_argument("--watch", type=float, default=0, help="refresh every N seconds")
    a = ap.parse_args(argv)
    while True:
        base = get_paths().outputs / lr.STUDY / "launch"
        dirs = [Path(a.launch).absolute()] if a.launch else sorted(p for p in base.glob("*") if (p / "launch.json").exists())
        if not dirs:
            print(f"nothing has been launched yet (no launch under {base})")
            return 1
        if a.watch:
            os.system("clear")
        print(report(dirs[-1]), flush=True)
        if not a.watch:
            return 0
        try:
            time.sleep(a.watch)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    sys.exit(main())
