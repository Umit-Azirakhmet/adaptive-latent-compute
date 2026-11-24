#!/usr/bin/env python3
"""Detached, resumable launcher for the RQ2.2 runs. **Dry run unless ``--go`` is given.**

    # what would run
    python experiments/rq2_2_ouro_grpo_rltt/scripts/launch_runs.py --mode seq
    # launch (survives the session; prints the supervisor pid and log)
    python .../launch_runs.py --mode seq --go
    # other choices
    python .../launch_runs.py --runs grpo_sokoban rltt_sokoban --mode conc --set batched_generation=true --go

* ``seq``: one run after another. ``conc``: all at once on the same GPU (check memory first).
* Code snapshot: the repo (with ``.git``) is copied to ``<outputs>/<study>/launch/<stamp>/code`` and the runs
  use that copy, so later edits cannot change a running experiment. A dirty git tree is refused
  (``--allow-dirty`` overrides), so every run maps to a commit.
* Every run: finished (``summary.json``) → skipped; a step checkpoint exists → resumed from the latest; a log
  directory without a checkpoint (crash before the first save) → moved to ``*.aborted-<stamp>`` and restarted.
* A crashed run is retried (resumed) up to ``--retries`` times. A failed run never stops the queue.
* ``--set`` is applied to EVERY run, so GRPO and RLTT always get the same overrides (fairness).
* ``qwen_grpo_sokoban`` / ``qwen_grpo_nestful`` queue the RQ2.1 dense runs (RQ2.1's own config and entry script, as a
  subprocess) with the same ``--steps`` / ``--set``; only their adapter folder is redirected to ``<adapters>/rl``.
* ``--go`` refuses to start when the GPU has less than ``--min-free-gb`` free.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.paths import get_paths, rl_checkpoint_root  # noqa: E402
from alc.rl.config import load_config  # noqa: E402

STUDY = "rq2_2_ouro_grpo_rltt"
CFG = f"experiments/{STUDY}/configs"
# dense comparison runs of RQ2.1: name -> (study, entry script, config, overrides that do not touch the update)
EXTERNAL = {f"qwen_grpo_{e}": ("rq2_1_qwen_grpo", "run_grpo.py", f"grpo_{e}", ["ckpt_root=rl"]) for e in ("sokoban", "nestful")}
MAIN_RUNS = ["grpo_sokoban", "rltt_sokoban", "grpo_nestful", "rltt_nestful"]  # Sokoban first (spec §4)


def entry(name: str) -> Tuple[str, str, str, List[str]]:
    """(study, entry script, config path relative to the repo, extra overrides) of a run name."""
    if name in EXTERNAL:
        study, script, cfg, extra = EXTERNAL[name]
        return study, script, f"experiments/{study}/configs/{cfg}.yaml", list(extra)
    return STUDY, "run_rl.py", f"{CFG}/{name}.yaml", []


def run_info(name: str, seed: Optional[int]) -> Tuple[str, Path, Path]:
    """(run_id, log dir, checkpoint root) exactly as alc.rl.cli derives them."""
    _, _, path, extra = entry(name)
    cfg = load_config(path, dict(kv.split("=", 1) for kv in extra))
    rid = cfg.run_id if seed is None else re.sub(r"_s\d+$", "", cfg.run_id) + f"_s{seed}"
    return rid, get_paths().outputs / cfg.study / rid, rl_checkpoint_root(cfg.ckpt_root)


def latest_checkpoint(ckpt_root: Path, run_id: str) -> Optional[Path]:
    """Newest complete step checkpoint (trainer_state.pt is written last)."""
    c = [p for p in (ckpt_root / f"{run_id}_steps").glob("step_*") if (p / "trainer_state.pt").exists()
         and (p / "adapter_model.safetensors").exists()]
    return max(c, key=lambda p: int(p.name.split("_")[1])) if c else None


def plan_run(out_dir: Path, ckpt_root: Path, run_id: str) -> Tuple[str, Optional[Path]]:
    """("skip" | "resume" | "restart" | "start", checkpoint)"""
    if (out_dir / "summary.json").exists():
        return "skip", None
    ck = latest_checkpoint(ckpt_root, run_id)
    if ck is not None:
        return "resume", ck
    return ("restart" if out_dir.exists() and any(out_dir.iterdir()) else "start"), None


def command(code: Path, name: str, args, ck: Optional[Path]) -> List[str]:
    study, script, path, extra = entry(name)
    c = [sys.executable, str(code / f"experiments/{study}/scripts/{script}"), "--config", path]
    if args.seed is not None:
        c += ["--seed", str(args.seed)]
    if args.steps is not None:
        c += ["--steps", str(args.steps)]
    if args.set or extra:
        c += ["--set", *args.set, *extra]
    return c + (["--resume", str(ck)] if ck else [])


def do_run(name: str, args, code: Path, log_dir: Path, env: dict) -> int:
    rc = 1
    for attempt in range(args.retries + 1):
        rid, out_dir, root = run_info(name, args.seed)
        action, ck = plan_run(out_dir, root, rid)
        if action == "skip":
            print(f"{name}: already finished", flush=True)
            return 0
        if action == "restart":
            old = out_dir.with_name(f"{out_dir.name}.aborted-{dt.datetime.now():%Y%m%d-%H%M%S}")
            out_dir.rename(old)
            print(f"{name}: no checkpoint; moved {out_dir} -> {old}", flush=True)
        cmd = command(code, name, args, ck)
        print(f"{dt.datetime.now():%F %T} {name} attempt {attempt + 1} ({action}): {' '.join(cmd)}", flush=True)
        with open(log_dir / f"{rid}.log", "a") as f:
            rc = subprocess.run(cmd, cwd=code, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        print(f"{dt.datetime.now():%F %T} {name} exit {rc}", flush=True)
        if rc == 0:
            return 0
    return rc


def supervise(args, code: Path, log_dir: Path) -> int:
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1",
           "ALC_OUTPUTS": str(get_paths().outputs)}
    res = {}
    if args.mode == "seq":
        for n in args.runs:
            res[n] = do_run(n, args, code, log_dir, env)
    else:
        def work(n):
            res[n] = do_run(n, args, code, log_dir, env)

        th = [threading.Thread(target=work, args=(n,)) for n in args.runs]
        [t.start() for t in th]
        [t.join() for t in th]
    (log_dir / "result.json").write_text(json.dumps(res, indent=1))
    print("RESULT", res, flush=True)
    return int(any(res.values()))


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def gpu_free_gb() -> Optional[float]:
    """Free memory of the GPU the runs will use (``configs/common/paths.yaml`` device); None if unknown."""
    try:
        idx = get_paths().device.split(":")[1] if ":" in get_paths().device else "0"
        vis = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
        out = subprocess.run(["nvidia-smi", "-i", vis[int(idx)] if vis else idx, "--query-gpu=memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        return float(out.strip().splitlines()[0]) / 1024
    except (OSError, ValueError, IndexError):
        return None


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=MAIN_RUNS, help="config names without .yaml")
    ap.add_argument("--mode", choices=["seq", "conc"], default="seq")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None, help="same for every run (matched rollout budget)")
    ap.add_argument("--set", nargs="*", default=[], help="overrides for EVERY run, key=value")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--min-free-gb", type=float, default=40.0, help="refuse --go below this free GPU memory (0 = off)")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--go", action="store_true", help="actually launch")
    ap.add_argument("--supervise", default=None, help=argparse.SUPPRESS)  # internal: launch dir
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser().parse_args(argv)
    if args.supervise:
        d = Path(args.supervise)
        return supervise(args, d / "code", d)
    for n in args.runs:
        rid, out_dir, root = run_info(n, args.seed)
        action, ck = plan_run(out_dir, root, rid)
        print(f"{n:24s} {action:8s} run_id={rid} ckpt={root / rid}" + (f" from {ck}" if ck else ""))
    dirty = git("status", "--porcelain")
    print(f"commit {git('rev-parse', '--short', 'HEAD')}{' (DIRTY tree)' if dirty else ''}; mode {args.mode}; "
          f"set {args.set}; steps {args.steps or 'config'}")
    if not args.go:
        print("dry run: nothing launched (add --go)")
        return 0
    if dirty and not args.allow_dirty:
        print("refusing to launch from a dirty git tree; commit first or pass --allow-dirty")
        return 2
    free = gpu_free_gb()
    if args.min_free_gb and free is not None and free < args.min_free_gb:
        print(f"refusing to launch: only {free:.1f} GB free on the GPU (need {args.min_free_gb:.0f}; --min-free-gb)")
        return 2
    d = get_paths().outputs / STUDY / "launch" / f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    (d / "code").mkdir(parents=True)
    tar = subprocess.Popen(["tar", "cf", "-", "--exclude=./outputs", "--exclude=__pycache__", "."], cwd=ROOT,
                           stdout=subprocess.PIPE)
    subprocess.run(["tar", "xf", "-", "-C", str(d / "code")], stdin=tar.stdout, check=True)
    if tar.wait() != 0:
        print("code snapshot failed")
        return 2
    (d / "launch.json").write_text(json.dumps({"argv": argv, "commit": git("rev-parse", "HEAD"), "dirty": bool(dirty)}))
    cmd = [sys.executable, str(d / f"code/experiments/{STUDY}/scripts/launch_runs.py"),
           *[a for a in argv if a != "--go"], "--supervise", str(d)]
    with open(d / "supervisor.log", "w") as f:
        # own session (setsid) + SIGHUP-free stdio: survives the terminal / ssh / IDE session
        p = subprocess.Popen(["nohup", *cmd], cwd=d / "code", stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True, env={**os.environ, "ALC_OUTPUTS": str(get_paths().outputs)})
    print(f"launched supervisor pid {p.pid} (stop everything: kill -- -{p.pid})\nlogs: {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
