"""Data access and statistics for the RQ2.1 + RQ2.2 Sokoban report. Everything comes from executed runs:

* ``train_log.jsonl`` / ``val_log.jsonl`` / ``rollouts.jsonl`` of the three 50-step runs;
* ``val_trajectories/*.jsonl`` (``scripts/val_trajectories.py``): every greedy episode on the 300 val boards, before
  (SFT) and after training.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs"
REPORT = ROOT / "experiments" / "rq2_2_ouro_grpo_rltt" / "report" / "rq2_sokoban"
RUNS = {"ouro_grpo": OUT / "rq2_2_ouro_grpo_rltt/rq22_ouro_grpo_sokoban_curriculum_s0",
        "ouro_rltt": OUT / "rq2_2_ouro_grpo_rltt/rq22_ouro_rltt_sokoban_curriculum_s0",
        "qwen_grpo": OUT / "rq2_1_qwen_grpo/rq21_qwen_grpo_sokoban_curriculum_s0"}
BEFORE = {"ouro_grpo": "ouro_sft", "ouro_rltt": "ouro_sft", "qwen_grpo": "qwen_sft"}
NAME = {"ouro_sft": "Ouro SFT", "ouro_grpo": "Ouro GRPO", "ouro_rltt": "Ouro RLTT", "qwen_sft": "Qwen SFT", "qwen_grpo": "Qwen GRPO"}
PHASES = ((1, 15, "easy"), (16, 35, "easy + medium"), (36, 50, "easy + medium + hard"))
DIFFS = ("easy", "medium", "hard")
BETA = 0.02
Z = 1.959963984540054


def jl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def train(run: str) -> List[Dict[str, Any]]:
    return jl(RUNS[run] / "train_log.jsonl")


def val(run: str) -> List[Dict[str, Any]]:
    return jl(RUNS[run] / "val_log.jsonl")


def rollouts(run: str) -> List[Dict[str, Any]]:
    return jl(RUNS[run] / "rollouts.jsonl")


def trajectories(model: str) -> List[Dict[str, Any]]:
    return jl(OUT / "rq2_2_ouro_grpo_rltt/val_trajectories" / f"{model}.jsonl")


# ------------------------------------------------------------------ statistics
def wilson(k: float, n: float) -> Tuple[float, float]:
    if not n:
        return (float("nan"), float("nan"))
    p, z2 = k / n, Z * Z
    c, h = p + z2 / (2 * n), Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return ((c - h) / (1 + z2 / n), (c + h) / (1 + z2 / n))


def unpaired_half(p1: float, n1: float, p2: float, n2: float) -> float:
    return Z * math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)


def paired(before: Sequence[bool], after: Sequence[bool]) -> Dict[str, float]:
    """Paired difference of two success vectors on the same boards: Wald CI and exact McNemar p (two-sided)."""
    n = len(before)
    if n != len(after):
        raise ValueError("paired vectors must have the same length")
    won = sum(1 for b, a in zip(before, after) if a and not b)
    lost = sum(1 for b, a in zip(before, after) if b and not a)
    d = (won - lost) / n
    half = Z * math.sqrt(max(0.0, won + lost - (won - lost) ** 2 / n)) / n
    m = won + lost
    if m:
        tail = sum(math.comb(m, i) for i in range(min(won, lost) + 1)) / 2 ** m
        p = min(1.0, 2 * tail)
    else:
        p = 1.0
    return {"n": n, "won": won, "lost": lost, "diff": d, "half": half, "p": p}


def cluster_mean(diffs: Sequence[float]) -> Tuple[float, float]:
    """Mean and 95% half-width of per-board differences (each board = one cluster of 8 attempts)."""
    n = len(diffs)
    mu = sum(diffs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in diffs) / (n - 1))
    return mu, Z * sd / math.sqrt(n)


def rolling(x: Sequence[float], w: int = 5) -> List[float]:
    """Trailing mean over at most ``w`` values."""
    return [sum(x[max(0, i - w + 1):i + 1]) / (i + 1 - max(0, i - w + 1)) for i in range(len(x))]


# ------------------------------------------------------------------ behaviour
def longest_run(actions: Sequence[str]) -> int:
    best = run = 0
    prev: Optional[str] = None
    for a in (x.strip() for x in actions):
        run = run + 1 if a == prev else 1
        best, prev = max(best, run), a
    return best


def is_echo(actions: Sequence[str]) -> bool:
    return longest_run(actions) >= 4


def replay(seed: int, difficulty: str, actions: Sequence[str]) -> Dict[str, Any]:
    """Re-play logged actions on the (deterministic) env. Returns layout, the state before every turn and after the last."""
    from alc.sokoban.env import SokobanTask

    env = SokobanTask(strict_seeds=False)
    env.reset(seed, difficulty)
    fixed = env.env.room_fixed.copy()
    states, infos = [env.state], []
    for a in actions:
        _, _, done, info = env.step(a)
        states.append(env.state)
        infos.append({k: info.get(k) for k in ("valid", "correct", "action", "action_is_effective", "is_push", "dist_before",
                                               "dist_after", "optimal_actions", "turn_type")})
        if done:
            break
    ok, solver = env.success, env.solver
    env.close()
    return {"fixed": fixed, "states": states, "infos": infos, "success": bool(ok), "targets": solver.targets}


FAILURES = ("deadlock", "repeat", "cycle", "out_of_moves")
FAIL_NAME = {"deadlock": "Deadlock (a box can no longer reach a target)", "repeat": "Repeats one move 4+ times in a row",
             "cycle": "Walks in circles", "out_of_moves": "Other: ran out of moves"}


def stuck_breakdown(recs: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Split the stuck (4+ identical moves in a row) episodes by how they ended; also when a deadlock first happened.

    ``dist[i]`` is the exact distance to a solution before turn i (``None`` = unsolvable); turns are counted from 1."""
    stuck = [r for r in recs if is_echo(r["actions"])]
    first = sorted(r["dist"].index(None) for r in recs if not r["success"] and r["dist"][-1] is None)
    n = len(first)
    med = float("nan") if not n else (first[n // 2] if n % 2 else (first[n // 2 - 1] + first[n // 2]) / 2)
    return {"stuck": len(stuck), "solved": sum(bool(r["success"]) for r in stuck),
            "deadlocked": sum(not r["success"] and r["dist"][-1] is None for r in stuck),
            "open": sum(not r["success"] and r["dist"][-1] is not None for r in stuck), "n_dead": n, "first_dead_median": med}


def flips(before: Sequence[str], after: Sequence[str]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """How boards changed, from per-board endings: (earlier ending of the newly solved, new ending of the newly failed)."""
    won: Dict[str, int] = {}
    lost: Dict[str, int] = {}
    for b, a in zip(before, after):
        if a == "solved" and b != "solved":
            won[b] = won.get(b, 0) + 1
        elif b == "solved" and a != "solved":
            lost[a] = lost.get(a, 0) + 1
    return won, lost


def failure_kind(rec: Dict[str, Any], states: Sequence[Any]) -> Optional[str]:
    """Why an unsolved episode failed (first matching rule). ``None`` for solved episodes."""
    if rec["success"]:
        return None
    if rec["dist"][-1] is None:
        return "deadlock"
    if is_echo(rec["actions"]):
        return "repeat"
    if len(set(states)) <= len(states) / 2:
        return "cycle"
    return "out_of_moves"
