"""Small episode-level metrics shared by training logs and validation."""

from __future__ import annotations

import math
import statistics
from typing import Dict, List, Sequence

from alc.interfaces.trainer import Episode


def max_repeat_run(actions: Sequence[str]) -> int:
    best = run = 0
    prev = None
    for a in actions:
        run = run + 1 if (prev is not None and a == prev) else 1
        best = max(best, run)
        prev = a
    return best


def is_echo_trap(ep: Episode, k: int = 4) -> bool:
    """01 §10: the episode repeats one action ≥ k times in a row (RAGEN collapse signature)."""
    return max_repeat_run([t.action_text.strip() for t in ep.turns]) >= k


def mean(xs: Sequence[float]) -> float:
    return float(statistics.fmean(xs)) if xs else float("nan")


def var(xs: Sequence[float]) -> float:
    return float(statistics.pvariance(xs)) if len(xs) > 1 else 0.0


def episode_summary(eps: Sequence[Episode]) -> Dict[str, float]:
    """Aggregate success / reward / format / echo / token stats over episodes."""
    if not eps:
        return {}
    turns = [t for e in eps for t in e.turns]
    rewards = [e.reward for e in eps]
    out: Dict[str, float] = {
        "episodes": float(len(eps)),
        "success_rate": mean([1.0 if e.success else 0.0 for e in eps]),
        "reward_mean": mean(rewards),
        "reward_var": var(rewards),
        "reward_std": math.sqrt(var(rewards)),
        "valid_format_rate": mean([1.0 if t.info.get("valid") else 0.0 for t in turns]),
        "per_turn_accuracy": mean([1.0 if t.info.get("correct") else 0.0 for t in turns]),
        "echo_trap_rate": mean([1.0 if is_echo_trap(e) else 0.0 for e in eps]),
        "turns_mean": mean([float(len(e.turns)) for e in eps]),
        "tokens_gen_mean": mean([float(sum(len(t.action_ids) for t in e.turns)) for e in eps]),
        "tokens_prefill_mean": mean([float(e.meta.get("tokens_prefill", 0)) for e in eps]),
        "flops_mean": mean([float(e.meta.get("flops", 0.0)) for e in eps]),
        "latency_s_mean": mean([float(e.meta.get("latency_s", 0.0)) for e in eps]),
    }
    comps: Dict[str, List[float]] = {}
    for e in eps:
        for k, v in e.reward_components.items():
            comps.setdefault(k, []).append(float(v))
    for k, v in comps.items():
        out[f"reward_{k}_mean"] = mean(v)
    by_diff: Dict[str, List[float]] = {}
    for e in eps:
        by_diff.setdefault(str(e.meta.get("difficulty")), []).append(1.0 if e.success else 0.0)
    for d, v in by_diff.items():
        out[f"success_rate/{d}"] = mean(v)
        out[f"episodes/{d}"] = float(len(v))
    return out
