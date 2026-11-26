#!/usr/bin/env python3
"""Read-only RQ3 status: pipeline runners, RL runs (progress, measured step time, ETA), latest validation, GPU.

    python experiments/rq3_depth_controller/scripts/status.py            # everything
    python experiments/rq3_depth_controller/scripts/status.py --events 10

ETA = median measured step time × steps left + validations left × the last measured validation time
(an estimate; nothing here launches or stops anything).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    out = []
    for l in p.read_text().splitlines():
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass  # a line being written
    return out


def runner_alive(pipe_dir: Path) -> Optional[bool]:
    """Is a run_pipeline.py process for this directory's step set running?"""
    name = pipe_dir.name
    pat = "run_pipeline.py" + ("" if name == "pipeline" else f" --set {name[len('pipeline_'):]}")
    try:
        out = subprocess.run(["pgrep", "-af", pat], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return None
    lines = [l for l in out.splitlines() if "python" in l and "pgrep" not in l and "bash -c" not in l]
    if name == "pipeline":
        lines = [l for l in lines if "--set" not in l]
    return bool(lines)


def run_eta(run: Path) -> Dict[str, Any]:
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    tl, vl = read_jsonl(run / "train_log.jsonl"), read_jsonl(run / "val_log.jsonl")
    total = int(cfg.get("steps", 0) or 0)
    step = tl[-1]["step"] if tl else 0
    times = [r["t_step_s"] for r in tl]
    med = statistics.median(times) if times else None
    val_every = int(cfg.get("val_every", 10) or 10)
    vals_left = len([s for s in range(step + 1, total + 1) if s % val_every == 0 or s == total])
    last_mtime = max((p.stat().st_mtime for p in run.glob("*.jsonl")), default=None)
    eta_s = None
    if med is not None and total:
        val_cost = med * 1.5  # one validation = 2 modes x val episodes, about 1-2 training steps (estimate)
        eta_s = med * (total - step) + vals_left * val_cost
    final = (run / "ckpt" / "final.pt").exists()
    return {"cfg": cfg, "step": step, "total": total, "median_step_s": med, "eta_s": 0 if final else eta_s,
            "final": final, "train": tl[-1] if tl else None, "val": vl[-1] if vl else None,
            "last_write": dt.datetime.fromtimestamp(last_mtime).strftime("%H:%M:%S") if last_mtime else None}


def fmt_s(s: Optional[float]) -> str:
    if s is None:
        return "?"
    s = int(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def gpu() -> str:
    try:
        u = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                                     "--format=csv,noheader"], text=True).strip()
        a = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                                    text=True).strip().replace("\n", "; ")
        return f"{u}   processes: {a or 'none'}"
    except Exception as e:  # pragma: no cover
        return f"nvidia-smi unavailable ({e})"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=int, default=4, help="last N events per pipeline")
    ap.add_argument("--outputs", default=None)
    a = ap.parse_args(argv)
    from alc.paths import get_paths

    out = Path(a.outputs) if a.outputs else get_paths().outputs / "rq3_depth_controller"
    now = dt.datetime.now()
    print(f"== RQ3 status {now:%Y-%m-%d %H:%M:%S}\nGPU: {gpu()}\n")
    for p in sorted(out.glob("pipeline*")):
        if not (p / "events.log").exists():
            continue
        st = json.loads((p / "status.json").read_text()) if (p / "status.json").exists() else {}
        alive = runner_alive(p)
        print(f"-- {p.name}: runner {'RUNNING' if alive else 'not running' if alive is False else '?'}")
        for name, s in st.items():
            print(f"   {name:30s} {s.get('status', '?'):12s} attempts {s.get('attempts', 0)}")
        ev = (p / "events.log").read_text().splitlines()[-a.events:]
        for l in ev:
            print("   | " + l[:200])
        print()
    runs = sorted((out / "rl").glob("*")) if (out / "rl").exists() else []
    for r in runs:
        e = run_eta(r)
        if not e["cfg"]:
            continue
        state = "DONE" if e["final"] else f"step {e['step']}/{e['total']}"
        line = (f"-- rl/{r.name}: {state}  median step {fmt_s(e['median_step_s'])}  last write {e['last_write']}")
        if not e["final"] and e["eta_s"] is not None:
            line += f"  ETA ~{fmt_s(e['eta_s'])} (~{(now + dt.timedelta(seconds=e['eta_s'])):%H:%M}, estimate)"
        print(line)
        t = e["train"]
        if t:
            print(f"   train@{t['step']}: success {t['success']:.3f}  C {t['C_compute']:.3f}  depth {t['mean_depth']:.2f}  "
                  f"entropy {t['entropy']:.3f}  zero-var {t['zero_var_frac']:.2f}  d1..4 "
                  f"{[round(t[f'frac_d{k}'], 2) for k in (1, 2, 3, 4)]}")
        v = e["val"]
        if v:
            for pre, lab in (("val/", "argmax"), ("val_s/", "sample")):
                if f"{pre}success" in v:
                    print(f"   val@{v['step']} {lab:6s}: success {v[f'{pre}success']:.3f}  C {v[f'{pre}C_compute']:.3f}  "
                          f"depth {v[f'{pre}mean_depth']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
