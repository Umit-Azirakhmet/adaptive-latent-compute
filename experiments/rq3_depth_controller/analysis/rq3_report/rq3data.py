"""Loaders for the RQ3 report (CPU only; reads logged results, never runs a model).

Sources: episode rows ``<outputs>/rq3_depth_controller/episodes/test/<policy>/sokoban_<diff>.jsonl`` (eval_policies.py),
state-level CSVs and the episode summary in ``experiments/rq3_depth_controller/results/``, RL run logs in
``<outputs>/rq3_depth_controller/rl/<run_id>/``, pipeline event logs. Episodes are replayed from (seed, actions) with
the real environment for the board figures; a replay that does not reproduce the logged outcome raises.
"""

from __future__ import annotations

import csv
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from alc.paths import get_paths  # noqa: E402

STUDY = ROOT / "experiments/rq3_depth_controller"
RESULTS = STUDY / "results"
REPORT = STUDY / "report/rq3_report"
OUT = get_paths().outputs / "rq3_depth_controller"
DIFFS = ("easy", "medium", "hard")
TURN_TYPES = ("planning", "dependency", "routine", "recovery")

# policy stem -> (short label for figures, family)
RL = {
    "rq3_night_sokoban_lam0.2_ep_s0_best": ("RL λ=0.2 (step 10)", "rl"),
    "rq3_sweep_sokoban_lam0.3_s0_step30": ("RL λ=0.3 seed 0 (step 30)", "rl"),
    "rq3_sweep_sokoban_lam0.1_s0_step30": ("RL λ=0.1 (step 30)", "rl"),
    "rq3_night_sokoban_lam0.3_ep_s1_best": ("RL λ=0.3 seed 1 (step 20)", "rl"),
    "rq3_night_sokoban_lam0.3_turnep_s0_best": ("RL per-turn, ep. scale (step 20)", "rl_turn"),
    "rq3_rerun_sokoban_lam0.3_rtg_s0_best": ("RL per-turn, turn scale (step 30)", "rl_turn"),
}
SUP = {"supervised_sokoban_as4": ("Supervised (none→4)", "sup"), "supervised_sokoban_drop": ("Supervised (none dropped)", "sup")}
FIXED = {f"fixed_d{d}": (f"Fixed d={d}", "fixed") for d in (1, 2, 3, 4)}
GATE = {f"gate_{t}": (f"Gate {t}", "gate") for t in ("0.3", "0.5", "0.7", "0.9")}

# RL runs: run_id -> description (training logs)
RUNS = {
    "rq3_pilot_sokoban_lam0_s0": "pilot, λ=0, 10 steps",
    "rq3_pilot_sokoban_lam0.1_s0": "pilot, λ=0.1, 10 steps",
    "rq3_sweep_sokoban_lam0.1_s0": "episode credit, λ=0.1",
    "rq3_sweep_sokoban_lam0.3_s0": "episode credit, λ=0.3",
    "rq3_rerun_sokoban_lam0.3_rtg_s0": "per-turn credit (turn scale), λ=0.3",
    "rq3_night_sokoban_lam0.3_turnep_s0": "per-turn credit (episode scale), λ=0.3",
    "rq3_night_sokoban_lam0.3_ep_s1": "episode credit, λ=0.3, seed 1",
    "rq3_night_sokoban_lam0.2_ep_s0": "episode credit, λ=0.2",
}


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def read_csv(p: Path) -> List[Dict[str, str]]:
    return list(csv.DictReader(open(p))) if p.exists() else []


def fnum(x: Any) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=None)
def episodes(policy: str, split: str = "test") -> List[Dict[str, Any]]:
    """Episode rows of a policy (all difficulties, in eval order: easy, medium, hard; seeds ascending)."""
    out = []
    for d in DIFFS:
        f = OUT / "episodes" / split / policy / f"sokoban_{d}.jsonl"
        if not (OUT / "episodes" / split / policy / f"sokoban_{d}.DONE").exists():
            raise FileNotFoundError(f"episode cell {policy}/{d} is not finished")
        out += read_jsonl(f)
    return out


def summary() -> Dict[str, Dict[str, Dict[str, Optional[float]]]]:
    """``{policy: {difficulty: {metric: value}}}`` from results/episodes_test_sokoban.csv."""
    out: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    for r in read_csv(RESULTS / "episodes_test_sokoban.csv"):
        out.setdefault(r["policy"], {})[r["difficulty"]] = {k: fnum(v) for k, v in r.items() if k not in ("policy", "env", "difficulty")}
    return out


def state_level() -> Dict[str, Dict[str, Dict[str, Optional[float]]]]:
    out: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    for name in ("test_v1", "test_v1_learned", "test_v1_rl"):
        for r in read_csv(RESULTS / f"state_level_{name}_sokoban.csv"):
            out.setdefault(r["policy"], {})[r["difficulty"]] = {k: fnum(v) for k, v in r.items() if k not in ("policy", "env", "difficulty")}
    return out


def state_rows(policy: str, name: str) -> List[Dict[str, Any]]:
    return read_jsonl(OUT / "state_level" / name / f"sokoban_{policy}.jsonl")


def train_log(run: str) -> List[Dict[str, Any]]:
    return read_jsonl(OUT / "rl" / run / "train_log.jsonl")


def val_log(run: str) -> List[Dict[str, Any]]:
    return read_jsonl(OUT / "rl" / run / "val_log.jsonl")


def rollouts(run: str) -> List[Dict[str, Any]]:
    return read_jsonl(OUT / "rl" / run / "rollouts.jsonl")


def run_config(run: str) -> Dict[str, Any]:
    p = OUT / "rl" / run / "config.json"
    return json.loads(p.read_text()) if p.exists() else {}


def pipeline_events() -> List[str]:
    lines = []
    for p in sorted(OUT.glob("pipeline*/events.log")):
        lines += [f"{p.parent.name}: {l}" for l in p.read_text().splitlines()]
    return lines


def wilson(k: float, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / den
    return (c - h, c + h)


def mcnemar(a: Sequence[bool], b: Sequence[bool]):
    """Exact two-sided McNemar on paired outcomes: (a wins, b wins, p)."""
    from scipy.stats import binomtest

    x = sum(1 for p, q in zip(a, b) if p and not q)
    y = sum(1 for p, q in zip(a, b) if q and not p)
    pv = binomtest(x, x + y, 0.5).pvalue if x + y else 1.0
    return x, y, float(pv)


def paired(policy_a: str, policy_b: str):
    A, B = episodes(policy_a), episodes(policy_b)
    ia, ib = [r["instance_id"] for r in A], [r["instance_id"] for r in B]
    if ia != ib:
        raise ValueError(f"{policy_a} and {policy_b} were not run on the same boards in the same order")
    return [r["solved"] for r in A], [r["solved"] for r in B]


# ------------------------------------------------------------------ replay
def replay(seed: int, difficulty: str, actions: Sequence[str]) -> Dict[str, Any]:
    """Re-run an episode in the real environment from its seed and logged action texts."""
    from alc.checker.sokoban_solver import SokobanState  # noqa: F401
    from alc.sokoban.env import SokobanTask

    t = SokobanTask(strict_seeds=False)
    t.reset(int(seed), difficulty)
    states, infos = [t.state], []
    fixed = t.env.room_fixed.copy()
    import numpy as np

    targets = {(int(r), int(c)) for r, c in zip(*np.where(fixed == 2))}
    for a in actions:
        _, _, done, info = t.step(a)
        infos.append(info)
        states.append(t.state)
        if done:
            break
    return {"fixed": fixed, "targets": targets, "states": states, "infos": infos, "success": bool(t.success),
            "optimal_len": t.optimal_len}
