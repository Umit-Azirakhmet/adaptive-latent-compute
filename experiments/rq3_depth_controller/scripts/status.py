#!/usr/bin/env python3
"""Read-only RQ3 status: pipeline runners, RL runs (progress, measured step time, ETA), latest validation, GPU.

    python experiments/rq3_depth_controller/scripts/status.py            # everything
    python experiments/rq3_depth_controller/scripts/status.py --events 10
    python experiments/rq3_depth_controller/scripts/status.py --watch 60     # refresh every minute
    python experiments/rq3_depth_controller/scripts/status.py --all          # older pipelines and runs too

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
sys.path.insert(0, str(Path(__file__).resolve().parent))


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

DIFFS = ("easy", "medium", "hard")


def bar(frac: float, width: int = 28) -> str:
    frac = max(0.0, min(1.0, frac))
    n = int(round(frac * width))
    return "[" + "#" * n + "-" * (width - n) + f"] {100 * frac:5.1f}%"


def policy_names(specs: List[str]) -> List[str]:
    """Same names eval_policies.parse_policies gives (without loading anything)."""
    out = []
    for sp in specs:
        kind, _, arg = sp.partition(":")
        if kind == "fixed":
            out.append(f"fixed_d{arg}")
        elif kind == "gate":
            out.append(f"gate_{float(arg):g}")
        elif kind == "oracle":
            out.append("oracle")
        elif kind == "controller":
            path, _, rest = arg.partition(":")
            mode, _, beta = rest.partition(":")
            out.append(f"{Path(path).stem}_{mode or 'argmax'}" + (f"_b{float(beta):g}" if beta else ""))
    return out


def cell_seconds(ep_root: Path) -> List[float]:
    """Measured wall time of every finished episode cell (from the DONE markers: 'N episodes in Xs')."""
    out = []
    for f in ep_root.glob("*/*.DONE"):
        try:
            out.append(float(f.read_text().split(" in ")[1].rstrip("s\n")))
        except (IndexError, ValueError):
            pass
    return out


def eval_progress(cmd: List[str], out: Path) -> Dict[str, Any]:
    specs = cmd[cmd.index("--policies") + 1:] if "--policies" in cmd else []
    split = cmd[cmd.index("--split") + 1] if "--split" in cmd else "test"
    root = out / "episodes" / split
    names = policy_names(specs)
    cells = [(n, d) for n in names for d in DIFFS]
    done = [c for c in cells if (root / c[0] / f"sokoban_{c[1]}.DONE").exists()]
    secs = cell_seconds(root)
    per = statistics.median(secs) if secs else 600.0
    return {"done": len(done), "total": len(cells), "eta_s": (len(cells) - len(done)) * per, "per_cell_s": per,
            "names": names}


def step_kind(step: Any) -> str:
    c = step.cmds[-1]
    return "train" if any("train_controller.py" in x for x in c) else ("eval" if "episodes" in c else "other")


def train_progress(step: Any, out: Path) -> Dict[str, Any]:
    cfg_path = step.cmds[-1][step.cmds[-1].index("--config") + 1]
    from alc.rl.config import load_raw

    cfg = load_raw(cfg_path)
    run_id = cfg.get("run_id", f"rq3_{Path(cfg_path).stem}_s{cfg.get('seed', 0)}")
    run = out / "rl" / run_id
    e = run_eta(run) if (run / "config.json").exists() else {"step": 0, "total": int(cfg["steps"]), "eta_s": None,
                                                              "final": False}
    if e.get("eta_s") is None:  # not started: use the last finished run's median step time
        fin = sorted((r for r in (out / "rl").glob("*") if (r / "ckpt" / "final.pt").exists()),
                     key=lambda r: (r / "ckpt" / "final.pt").stat().st_mtime)  # most recent finished run last
        meds = [run_eta(r)["median_step_s"] for r in fin]
        meds = [m for m in meds if m]
        med = meds[-1] if meds else 180.0
        n_val = int(cfg["steps"]) // int(cfg.get("val_every", 10)) + 1
        e["eta_s"] = med * int(cfg["steps"]) + n_val * med * 1.5
    e["run_id"] = run_id
    e["total"] = e.get("total") or int(cfg["steps"])
    return e


def watchdog_state(p: Path) -> str:
    name = p.name
    st = "main" if name == "pipeline" else name[len("pipeline_"):]
    try:
        o = subprocess.run(["pgrep", "-af", f"watchdog.py --set {st}"], capture_output=True, text=True).stdout
        alive = any("python" in l and "bash -c" not in l for l in o.splitlines())
    except FileNotFoundError:
        alive = None
    last = ""
    if (p / "watchdog.log").exists():
        ls = (p / "watchdog.log").read_text().splitlines()
        last = ls[-1] if ls else ""
    if alive is None and not last:
        return ""
    return f"watchdog {'RUNNING' if alive else 'not running'}" + (f" | {last[:150]}" if last else "")


def pipeline_view(p: Path, out: Path, now: dt.datetime, n_events: int) -> None:
    st = json.loads((p / "status.json").read_text()) if (p / "status.json").exists() else {}
    alive = runner_alive(p)
    name = p.name
    step_set = "main" if name == "pipeline" else name[len("pipeline_"):]
    try:
        import run_pipeline as rp

        steps = {s.name: s for s in rp.STEP_SETS[step_set]()} if step_set in rp.STEP_SETS else {}
    except Exception:
        steps = {}
    ev = (p / "events.log").read_text().splitlines()
    finished = bool(ev) and ("PIPELINE DONE" in ev[-1])
    n_done = sum(1 for v in st.values() if v.get("status") == "done")
    head = "DONE" if finished else ("RUNNING" if alive else "STOPPED")
    print(f"== {name}: runner {head}   steps {n_done}/{len(st)} {bar(n_done / max(1, len(st)))}")
    wd = watchdog_state(p)
    if wd:
        print(f"   {wd}")
    total_eta = 0.0
    for nm, v in st.items():
        s = v.get("status", "?")
        line = f"   {nm:28s} {s:10s}"
        stp = steps.get(nm)
        if stp is not None and s in ("running", "pending"):
            k = step_kind(stp)
            if k == "eval":
                ep = eval_progress(stp.cmds[-1], out)
                line += f" cells {ep['done']}/{ep['total']} {bar(ep['done'] / max(1, ep['total']))}" \
                        f"  ~{fmt_s(ep['eta_s'])} left (≈{fmt_s(ep['per_cell_s'])}/cell)"
                total_eta += ep["eta_s"]
            elif k == "train":
                tp = train_progress(stp, out)
                line += f" step {tp['step']}/{tp['total']} {bar(tp['step'] / max(1, tp['total']))}  ~{fmt_s(tp['eta_s'])} left"
                total_eta += tp["eta_s"] or 0.0
        elif s == "done" and v.get("seconds"):
            line += f" in {fmt_s(v['seconds'])}"
        print(line)
    if not finished and total_eta:
        print(f"   ETA all steps: ~{fmt_s(total_eta)} -> ~{(now + dt.timedelta(seconds=total_eta)):%a %H:%M} (estimate)")
    for l in ev[-n_events:]:
        print("   | " + l[:200])
    print()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=int, default=4, help="last N events per pipeline")
    ap.add_argument("--outputs", default=None)
    ap.add_argument("--all", action="store_true", help="all pipelines and RL runs (default: the latest)")
    ap.add_argument("--watch", type=float, default=0, metavar="SECONDS", help="refresh every SECONDS (Ctrl-C to stop)")
    a = ap.parse_args(argv)
    if a.watch:
        import time

        rest = [x for x in (argv if argv is not None else sys.argv[1:]) if x not in ("--watch", str(a.watch))]
        rest = [x for i, x in enumerate(rest) if not (i > 0 and rest[i - 1] == "--watch")]
        try:
            while True:
                print("\033[2J\033[H", end="")
                main([x for x in rest if not x.startswith("--watch")])
                time.sleep(a.watch)
        except KeyboardInterrupt:
            return 0
    from alc.paths import get_paths

    out = Path(a.outputs) if a.outputs else get_paths().outputs / "rq3_depth_controller"
    now = dt.datetime.now()
    print(f"== RQ3 status {now:%Y-%m-%d %H:%M:%S}\nGPU: {gpu()}\n")
    pipes = [p for p in sorted(out.glob("pipeline*")) if (p / "events.log").exists()]
    if not a.all:  # only the most recent pipeline unless --all
        pipes = sorted(pipes, key=lambda p: (p / "events.log").stat().st_mtime)[-1:]
    for p in pipes:
        pipeline_view(p, out, now, a.events)
    runs = sorted((out / "rl").glob("*"), key=lambda r: r.stat().st_mtime) if (out / "rl").exists() else []
    if not a.all:
        runs = runs[-2:]
    for r in runs:
        e = run_eta(r)
        if not e["cfg"]:
            continue
        state = "DONE" if e["final"] else f"step {e['step']}/{e['total']}"
        line = (f"-- rl/{r.name}: {state}  median step {fmt_s(e['median_step_s'])}  last write {e['last_write']}")
        if not e["final"] and e["total"]:
            line += "\n   " + bar(e["step"] / e["total"])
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
