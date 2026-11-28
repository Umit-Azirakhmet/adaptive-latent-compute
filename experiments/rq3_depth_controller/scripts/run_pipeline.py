#!/usr/bin/env python3
"""Run the RQ3 GPU/CPU steps in order, retry failures, resume where a previous run stopped.

    python experiments/rq3_depth_controller/scripts/run_pipeline.py            # run (skips steps marked DONE)
    python experiments/rq3_depth_controller/scripts/run_pipeline.py --list     # steps, lanes, deps, state
    python experiments/rq3_depth_controller/scripts/run_pipeline.py --only pilot_lam0 --force-gpu

Lanes run concurrently (A and B share the A100; peak ~30 GB each); steps in a lane run in order and wait for
their dependencies. Every step's command resumes from its own progress (feature shards, scored states, controller
``ckpt/last.pt``, finished episode cells), so a retry or a re-run of this script continues instead of restarting.
A step is retried up to ``--max-attempts`` times; if it still fails, its lane stops, dependent steps are skipped,
and the script exits 1. Markers/logs: ``<outputs>/rq3_depth_controller/pipeline/`` (``events.log``, ``status.json``,
``<step>.DONE``, ``logs/<step>.a<k>.log``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

PY = "/home/achowd10/miniconda3/envs/alc/bin/python"
S = "experiments/rq3_depth_controller/scripts"
R = "experiments/rq3_depth_controller/results"
C = "experiments/rq3_depth_controller/configs"


@dataclass
class Step:
    name: str
    lane: str
    cmds: List[List[str]]
    deps: List[str] = field(default_factory=list)
    gpu: bool = True


def default_steps() -> List[Step]:
    val_states = "outputs/rq3_depth_controller/val_labels/eval_b_states_val.jsonl"
    st = [
        Step("feat_test", "A", [[PY, f"{S}/cache_features.py", "--states", "outputs/rq1_depth_sweep/eval_b_states.jsonl",
                                 "--name", "test_v1"]]),
        Step("feat_val", "A", [[PY, f"{S}/cache_features.py", "--states", val_states, "--name", "val_v1"]]),
        Step("sok_val_labels", "A", [[PY, f"{S}/build_val_labels.py", "score-sokoban"]]),
        Step("pilot_lam0", "A", [[PY, f"{S}/train_controller.py", "--config", f"{C}/pilot_sokoban_lam0.yaml"]]),
        Step("pilot_lam0.1", "A", [[PY, f"{S}/train_controller.py", "--config", f"{C}/pilot_sokoban_lam0.1.yaml"]]),
        Step("base_sokoban_test", "A", [[PY, f"{S}/eval_policies.py", "episodes", "--env", "sokoban", "--split", "test",
                                         "--policies", "fixed:1", "fixed:2", "fixed:3", "fixed:4", "gate:0.3",
                                         "gate:0.5", "gate:0.7", "gate:0.9", "oracle"]]),
    ]
    st += [Step(f"nes_val_d{d}", "B", [[PY, f"{S}/build_val_labels.py", "nestful-depth", "--depth", str(d)]])
           for d in (1, 2, 3, 4)]
    cpu = [[PY, f"{S}/build_val_labels.py", "labels"]]
    for e in ("sokoban", "nestful"):
        cpu += [[PY, f"{S}/train_supervised.py", "--env", e, "--none-mode", m] for m in ("as4", "drop")]
        cpu += [[PY, f"{S}/tune_uncertainty.py", "--env", e]]
        cpu += [[PY, f"{S}/eval_policies.py", "state", "--env", e, "--name", "test_v1_learned", "--policies",
                 f"controller:{R}/supervised_{e}_as4.pt", f"controller:{R}/supervised_{e}_drop.pt",
                 f"uncertainty:{R}/uncertainty_rules_{e}.json"]]
    st.append(Step("supervised_and_uncertainty", "C", cpu,
                   deps=["feat_test", "feat_val", "sok_val_labels"] + [f"nes_val_d{d}" for d in (1, 2, 3, 4)], gpu=False))
    return st


def sweep_steps(env: str, lams: Sequence[str], prefix: str = "sweep") -> List[Step]:
    """One λ after another in a single lane (two concurrent runs need ~2 × 40 GB and ran out of memory, R15):
    train_controller with ``configs/<prefix>_<env>_lam<λ>.yaml``."""
    return [Step(f"{prefix}_{env}_lam{l}", "L", [[PY, f"{S}/train_controller.py", "--config",
                                                   f"{C}/{prefix}_{env}_lam{l}.yaml"]]) for l in lams]


def next_steps() -> List[Step]:
    """2026-11-26 chain (R17): test-evaluate the sweep's step-30 checkpoints, rerun λ = 0.3 with per-turn credit, then
    test-evaluate the rerun's best checkpoint. One GPU job at a time (single lane)."""
    rl = "outputs/rq3_depth_controller/rl"
    ck = f"{R}/controllers"
    s30 = {l: f"{ck}/rq3_sweep_sokoban_lam{l}_s0_step30.pt" for l in ("0.1", "0.3")}
    best = f"{ck}/rq3_rerun_sokoban_lam0.3_rtg_s0_best.pt"
    ev = [PY, f"{S}/eval_policies.py", "episodes", "--env", "sokoban", "--split", "test", "--policies"]
    return [
        Step("eval_sweep_step30", "L",
             [["cp", f"{rl}/rq3_sweep_sokoban_lam{l}_s0/ckpt/step_0030.pt", s30[l]] for l in ("0.3", "0.1")]
             + [ev + [f"controller:{s30['0.3']}:argmax", f"controller:{s30['0.3']}:sample",
                      f"controller:{s30['0.1']}:argmax", f"controller:{s30['0.1']}:sample"]]),
        Step("rerun_lam0.3_rtg", "L", [[PY, f"{S}/train_controller.py", "--config", f"{C}/rerun_sokoban_lam0.3_rtg.yaml"]]),
        Step("eval_rerun_best", "L", [ev + [f"controller:{best}:argmax", f"controller:{best}:sample"]]),
    ]


def night_steps() -> List[Step]:
    """Overnight 2026-11-26/27, Sokoban, one GPU job at a time: supervised MLP on test episodes; corrected per-turn
    credit (R18); λ = 0.3 with seed 1 (reproducibility); λ = 0.2 (another curve point). Each training run is
    followed by a test evaluation of its best-validation checkpoint (argmax + sampled)."""
    ck = f"{R}/controllers"
    ev = [PY, f"{S}/eval_policies.py", "episodes", "--env", "sokoban", "--split", "test", "--policies"]
    st = [Step("eval_supervised", "L", [ev + [f"controller:{R}/supervised_sokoban_as4.pt:argmax",
                                               f"controller:{R}/supervised_sokoban_drop.pt:argmax"]])]
    for stem, seed in (("night_sokoban_lam0.3_turnep", 0), ("night_sokoban_lam0.3_ep", 1), ("night_sokoban_lam0.2_ep", 0)):
        best = f"{ck}/rq3_{stem}_s{seed}_best.pt"
        st.append(Step(f"train_{stem}", "L", [[PY, f"{S}/train_controller.py", "--config", f"{C}/{stem}.yaml"]]))
        st.append(Step(f"eval_{stem}", "L", [ev + [f"controller:{best}:argmax", f"controller:{best}:sample"]]))
    return st


def rq4_fixed_steps() -> List[Step]:
    """RQ4 frugal (Sokoban): budget B, then fixed team / no-validator / single-agent conditions on 300 test boards."""
    S4 = "experiments/rq4_multiagent_budget/scripts"
    rq3 = f"{R}/controllers/rq3_night_sokoban_lam0.2_ep_s0_best.pt"
    conds = ["single:d2", "single:d3", f"single:ctrl:{rq3}", "team:P2E2V2", "team:P3E1V3", "team:P4E1V2", "noval:P3E1"]
    return [Step("rq4_budget", "L", [[PY, f"{S4}/eval_team.py", "budget", "--per-diff", "32"]]),
            Step("rq4_fixed_conditions", "L", [[PY, f"{S4}/eval_team.py", "episodes", "--split", "test", "--per-diff", "100",
                                                "--conditions", *conds]])]


def rq4_learned_steps() -> List[Step]:
    """RQ4 frugal learned allocation: one λ, 25 steps, then the best checkpoint on the same 300 test boards."""
    S4 = "experiments/rq4_multiagent_budget/scripts"
    best = "experiments/rq4_multiagent_budget/results/controllers/rq4_team_learned_lam0.2_s0_best.pt"
    return [Step("rq4_train_learned", "L", [[PY, f"{S4}/train_team_controller.py", "--config",
                                             "experiments/rq4_multiagent_budget/configs/team_learned_lam0.2.yaml"]]),
            Step("rq4_eval_learned", "L", [[PY, f"{S4}/eval_team.py", "episodes", "--split", "test", "--per-diff", "100",
                                            "--conditions", f"team:ctrl:{best}"]])]


def rq4_ablation_steps() -> List[Step]:
    """RQ4 role-backbone ablation (Akash, 2026-11-27): role probe of the base and RL models, then teams with a base-model
    planner/validator and a base / SFT / RL executor (all d=3, no budget cap), an all-SFT team at the same depths, and
    single agents at d=3 (base, RL) on the 300 test boards."""
    S4 = "experiments/rq4_multiagent_budget/scripts"
    conds = ["team:P3E3V3@P=base,E=base,V=base", "team:P3E3V3@P=base,E=sft,V=base", "team:P3E3V3@P=base,E=rl,V=base",
             "team:P3E3V3", "single:d3@E=base", "single:d3@E=rl", "single:d3"]
    return [Step("rq4_probe_base", "L", [[PY, f"{S4}/probe_roles.py", "--policy", "ouro_base"]]),
            Step("rq4_probe_rl", "L", [[PY, f"{S4}/probe_roles.py", "--policy", "rl/rq22_ouro_grpo_sokoban_curriculum_s0"]]),
            Step("rq4_ablation_conditions", "L", [[PY, f"{S4}/eval_team.py", "episodes", "--split", "test", "--per-diff", "100",
                                                   "--budget", "none", "--tag", "ablation", "--conditions", *conds]])]


STEP_SETS = {"main": default_steps, "sweep_sokoban": lambda: sweep_steps("sokoban", ["0.1", "0.3"]),
             "next": next_steps, "night": night_steps, "rq4_fixed": rq4_fixed_steps, "rq4_learned": rq4_learned_steps,
             "rq4_ablation": rq4_ablation_steps}


class Pipeline:
    def __init__(self, steps: Sequence[Step], root: Path, *, max_attempts: int = 3, backoff_s: float = 60.0,
                 env: Optional[Dict[str, str]] = None, cwd: Path = ROOT, poll_s: float = 10.0) -> None:
        self.steps = {s.name: s for s in steps}
        self.order = [s.name for s in steps]
        self.root = Path(root)
        self.max_attempts, self.backoff_s, self.poll_s = max_attempts, backoff_s, poll_s
        self.env = env if env is not None else {**os.environ, "PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1",
                                                "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
        self.cwd = cwd
        self.lock = threading.Lock()
        self.state: Dict[str, Dict] = {}
        (self.root / "logs").mkdir(parents=True, exist_ok=True)
        for n in self.order:
            self.state[n] = {"status": "done" if self.done(n) else "pending", "attempts": 0}

    def done(self, name: str) -> bool:
        return (self.root / f"{name}.DONE").exists()

    def event(self, msg: str) -> None:
        line = f"[{dt.datetime.now().isoformat(timespec='seconds')}] {msg}"
        with self.lock:
            with open(self.root / "events.log", "a") as f:
                f.write(line + "\n")
            print(line, flush=True)

    def save_status(self) -> None:
        with self.lock:
            tmp = self.root / "status.json.tmp"
            tmp.write_text(json.dumps(self.state, indent=2))
            tmp.replace(self.root / "status.json")

    def set(self, name: str, **kw) -> None:
        with self.lock:
            self.state[name].update(kw)
        self.save_status()

    def run_step(self, s: Step) -> bool:
        for att in range(1, self.max_attempts + 1):
            self.set(s.name, status="running", attempts=att, started=time.time())
            self.event(f"START {s.name} (attempt {att}/{self.max_attempts})")
            t0 = time.time()
            rc = 0
            log = self.root / "logs" / f"{s.name}.a{att}.log"
            with open(log, "w") as f:
                for cmd in s.cmds:
                    f.write(f"$ {' '.join(cmd)}\n")
                    f.flush()
                    rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=self.env, cwd=str(self.cwd))
                    if rc != 0:
                        break
            if rc == 0:
                (self.root / f"{s.name}.DONE").write_text(f"{time.time() - t0:.0f}s, attempt {att}\n")
                self.set(s.name, status="done", seconds=round(time.time() - t0))
                self.event(f"OK {s.name} in {(time.time() - t0) / 60:.1f} min")
                return True
            tail = log.read_text(errors="replace").strip().splitlines()[-1:] or [""]
            self.event(f"FAIL {s.name} rc={rc} after {(time.time() - t0) / 60:.1f} min: {tail[0][:200]} (log {log})")
            if att < self.max_attempts:
                self.event(f"RETRY {s.name} in {self.backoff_s:.0f}s (resumes from saved progress)")
                time.sleep(self.backoff_s)
        self.set(s.name, status="failed")
        self.event(f"GAVE UP {s.name}")
        return False

    def wait_deps(self, s: Step) -> bool:
        while True:
            st = [self.state[d]["status"] for d in s.deps]
            if all(x == "done" for x in st):
                return True
            if any(x in ("failed", "skipped") for x in st):
                return False
            time.sleep(self.poll_s)

    def lane(self, names: List[str]) -> None:
        for i, n in enumerate(names):
            s = self.steps[n]
            if self.state[n]["status"] == "done":
                continue
            if not self.wait_deps(s):
                self.set(n, status="skipped")
                self.event(f"SKIP {n}: a dependency failed")
                continue
            if not self.run_step(s):
                for m in names[i + 1:]:
                    if self.state[m]["status"] != "done":
                        self.set(m, status="skipped")
                        self.event(f"SKIP {m}: earlier step {n} in lane {s.lane} failed")
                return

    def run(self, only: Optional[List[str]] = None) -> int:
        names = [n for n in self.order if only is None or n in only]
        for n in self.order:
            if n not in names and self.state[n]["status"] != "done":
                self.state[n]["status"] = "not_selected"
        lanes: Dict[str, List[str]] = {}
        for n in names:
            lanes.setdefault(self.steps[n].lane, []).append(n)
        self.save_status()
        self.event(f"PIPELINE START lanes={ {k: v for k, v in lanes.items()} } done={[n for n in names if self.done(n)]}")
        th = [threading.Thread(target=self.lane, args=(v,), daemon=True) for v in lanes.values()]
        for t in th:
            t.start()
        for t in th:
            t.join()
        bad = [n for n in names if self.state[n]["status"] != "done"]
        self.event("PIPELINE DONE" if not bad else f"PIPELINE FAILED: not done {bad}")
        return 0 if not bad else 1


def gpu_busy_mb() -> int:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
        return max(int(x) for x in out.split())
    except Exception:
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="main", choices=sorted(STEP_SETS), help="which step set to run")
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--backoff", type=float, default=60.0)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force-gpu", action="store_true", help="start even if the GPU already has memory in use")
    a = ap.parse_args(argv)
    from alc.paths import get_paths

    root = get_paths().outputs / "rq3_depth_controller" / ("pipeline" if a.set == "main" else f"pipeline_{a.set}")
    steps = STEP_SETS[a.set]()
    p = Pipeline(steps, root, max_attempts=a.max_attempts, backoff_s=a.backoff)
    if a.list:
        for s in steps:
            print(f"{s.lane}  {s.name:28s} {p.state[s.name]['status']:8s} deps={s.deps}")
        return 0
    used = gpu_busy_mb()
    if used > 2000 and not a.force_gpu:
        print(f"GPU already has {used} MiB in use; refusing (use --force-gpu)")
        return 2
    return p.run(a.only)


if __name__ == "__main__":
    sys.exit(main())
