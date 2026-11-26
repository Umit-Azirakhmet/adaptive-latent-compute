"""One evaluation harness for every depth policy (RQ3 spec §5-6).

**State level** (CPU once features are cached): a policy picks a depth for each cached RQ1 Eval B state; its
correctness, generated tokens and FLOPs at that depth are looked up from RQ1's per-state records
(``rq1_turns.jsonl``, one greedy answer per state and depth; labels v1 = the same answers). The exit gate is
read from RQ1's gate rows. Gives per-turn accuracy vs compute, Spearman ρ with the oracle depth,
over-/under-thinking and depth by turn type. These states are the TEST split: evaluation only.

**Episode level** (GPU): rows written by :func:`alc.controller.rollout.episode_record`; success, C_compute,
FLOPs, depth by turn index / type.

Plus curve utilities: interpolation at matched compute, compute at matched success, Pareto area, and a
cluster (instance) bootstrap for CIs.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from alc.controller.baselines import TurnBatch
from alc.controller.compute import controller_flops
from alc.controller.features import Loop1Features

TURN_TYPES = ("planning", "dependency", "routine", "recovery")


# --------------------------------------------------------------------------- RQ1 per-state records
def load_rq1_turns(path: Path, conditions: Optional[Iterable[str]] = None) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """``{condition: {state_hash: row}}``; first row per (condition, state) (RQ1's file has 23 duplicate states)."""
    want = set(conditions) if conditions else None
    out: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            c = r["condition"]
            if want is not None and c not in want:
                continue
            out[c].setdefault(r["state_hash"], r)
    return dict(out)


def check_labels_vs_turns(labels: Dict[str, Dict[str, Any]], turns: Dict[str, Dict[str, Dict[str, Any]]]) -> Dict[str, int]:
    """Count label states whose ``correct_at_depth[d-1]`` disagrees with RQ1's ``ouro_d{d}`` row (should be 0)."""
    n_missing = n_bad = 0
    for h, lab in labels.items():
        for d in (1, 2, 3, 4):
            row = turns.get(f"ouro_d{d}", {}).get(h)
            if row is None:
                n_missing += 1
            elif bool(row["correct"]) != bool(lab["correct_at_depth"][d - 1]):
                n_bad += 1
    return {"states": len(labels), "missing_rows": n_missing, "disagreements": n_bad}


def state_batch(hashes: Sequence[str], labels: Dict[str, Dict[str, Any]], cache: Optional[Dict[str, Any]] = None) -> TurnBatch:
    feats = None
    if cache is not None:
        idx = np.array([cache["index"][h] for h in hashes], np.int64)
        f: Loop1Features = cache["features"]
        feats = Loop1Features(f.pooled[idx], f.entropy[idx], f.maxprob[idx], f.prompt_tokens[idx], f.obs_tokens[idx])
    return TurnBatch(features=feats, turn_idx=np.array([labels[h]["turn_idx"] for h in hashes], np.int64),
                     budget=np.ones(len(hashes), np.float32), role=np.zeros(len(hashes), np.int64),
                     state_hash=list(hashes),
                     meta={"instance_id": [labels[h]["instance_id"] for h in hashes],
                           "difficulty": [labels[h]["difficulty"] for h in hashes]})


def _state_row(h: str, lab: Dict[str, Any], d: float, correct: bool, r: Dict[str, Any], policy: str,
               loop_tokens: float, flops: float, ctrl: float) -> Dict[str, Any]:
    od = lab["oracle_depth"]
    return {"policy": policy, "state_hash": h, "env": lab["env"], "difficulty": lab["difficulty"],
            "instance_id": lab["instance_id"], "turn_idx": lab["turn_idx"], "turn_type": lab["turn_type"],
            "depth": d, "correct": bool(correct), "valid": bool(r.get("valid_format")),
            "gen_tokens": int(r["gen_tokens"]), "loop_tokens": float(loop_tokens), "prefill_tokens": int(r["prefill_tokens"]),
            "flops_gen": float(r["FLOPs"]), "flops_ctrl": float(ctrl), "flops_total": float(r["FLOPs"]) + float(ctrl),
            "oracle_depth": od}


def eval_rule_states(rule: Any, hashes: Sequence[str], labels: Dict[str, Dict[str, Any]],
                     turns: Dict[str, Dict[str, Dict[str, Any]]], cache: Optional[Dict[str, Any]] = None,
                     policy: Optional[str] = None) -> List[Dict[str, Any]]:
    """Per-state rows for a depth rule (fixed / uncertainty / oracle / learned)."""
    needs = bool(getattr(rule, "needs_features", False))
    if needs and cache is None:
        raise ValueError(f"{getattr(rule, 'name', rule)} needs a feature cache")
    b = state_batch(hashes, labels, cache if needs else None)
    if not needs:
        b.state_hash = list(hashes)
    depths = np.asarray(rule.choose(b).depths, np.int64)
    rows = []
    for k, (h, d) in enumerate(zip(hashes, depths.tolist())):
        r = turns[f"ouro_d{d}"][h]
        ctrl = controller_flops(int(b.features.prompt_tokens[k])) if needs and b.features is not None else 0.0
        rows.append(_state_row(h, labels[h], d, bool(labels[h]["correct_at_depth"][d - 1]), r,
                               policy or rule.name, d * int(r["gen_tokens"]), float(r["FLOPs"]), ctrl))
    return rows


def eval_gate_states(threshold: float, hashes: Sequence[str], labels: Dict[str, Dict[str, Any]],
                     turns: Dict[str, Dict[str, Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Per-state rows for RQ1's gate run at ``threshold`` (realized depth per token, executed depth 4)."""
    cond = f"ouro_gate_{threshold:g}"
    if cond not in turns:
        raise KeyError(f"no RQ1 rows for {cond}")
    rows = []
    for h in hashes:
        r = turns[cond][h]
        d = float(r["depth_per_turn"])  # mean realized loops over the turn's tokens
        rows.append(_state_row(h, labels[h], d, bool(r["correct"]), r, f"gate_{threshold:g}",
                               d * int(r["gen_tokens"]), float(r["FLOPs"]), 0.0))
    return rows


# --------------------------------------------------------------------------- statistics
def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 3:
        return None
    from scipy.stats import spearmanr

    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(spearmanr(x, y).correlation)


def cluster_bootstrap(rows: Sequence[Dict[str, Any]], stat: Callable[[List[Dict[str, Any]]], Optional[float]],
                      cluster: str = "instance_id", n: int = 1000, seed: int = 0) -> Tuple[Optional[float], Optional[float]]:
    """95% percentile CI of ``stat`` resampling whole instances (states of one episode are correlated)."""
    groups: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r[cluster]].append(r)
    keys = list(groups)
    if len(keys) < 2:
        return None, None
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        sample = [r for k in rng.choices(keys, k=len(keys)) for r in groups[k]]
        v = stat(sample)
        if v is not None:
            vals.append(v)
    if not vals:
        return None, None
    vals.sort()
    return vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]


def _acc(rows):
    return sum(r["correct"] for r in rows) / len(rows) if rows else None


def _ccomp(rows):
    n = sum(r["gen_tokens"] for r in rows)
    return sum(r["loop_tokens"] for r in rows) / (4 * n) if n else None


def summarize_states(rows: Sequence[Dict[str, Any]], *, n_boot: int = 1000) -> Dict[str, Any]:
    """Accuracy, C_compute (token-weighted), FLOPs/state, ρ with oracle, over-/under-thinking, depth by turn type."""
    rows = list(rows)
    if not rows:
        return {}
    solv = [r for r in rows if r["oracle_depth"] != "none"]
    none = [r for r in rows if r["oracle_depth"] == "none"]
    out: Dict[str, Any] = {
        "n_states": len(rows), "n_instances": len({r["instance_id"] for r in rows}),
        "accuracy": _acc(rows), "valid_rate": sum(r["valid"] for r in rows) / len(rows),
        "C_compute": _ccomp(rows), "mean_depth": float(np.mean([r["depth"] for r in rows])),
        "flops_per_state": float(np.mean([r["flops_total"] for r in rows])),
        "flops_ctrl_per_state": float(np.mean([r["flops_ctrl"] for r in rows])),
        "spearman_oracle": spearman([r["depth"] for r in solv], [int(r["oracle_depth"]) for r in solv]),
        "over_thinking": (sum(r["depth"] > int(r["oracle_depth"]) for r in solv) / len(solv)) if solv else None,
        "under_thinking": (sum(r["depth"] < int(r["oracle_depth"]) for r in solv) / len(solv)) if solv else None,
        "exact_oracle": (sum(r["depth"] == int(r["oracle_depth"]) for r in solv) / len(solv)) if solv else None,
        "n_solvable": len(solv), "mean_depth_none_states": float(np.mean([r["depth"] for r in none])) if none else None,
    }
    for tt in TURN_TYPES:
        sub = [r for r in rows if r["turn_type"] == tt]
        out[f"depth_{tt}"] = float(np.mean([r["depth"] for r in sub])) if sub else None
        out[f"acc_{tt}"] = _acc(sub)
    if n_boot:
        out["accuracy_lo"], out["accuracy_hi"] = cluster_bootstrap(rows, _acc, n=n_boot)
    return out


def summarize_episodes(rows: Sequence[Dict[str, Any]], *, n_boot: int = 1000, max_turn_idx: int = 20) -> Dict[str, Any]:
    rows = list(rows)
    if not rows:
        return {}

    def succ(rs):
        return sum(r["solved"] for r in rs) / len(rs) if rs else None

    out: Dict[str, Any] = {
        "n_episodes": len(rows), "success": succ(rows),
        "C_compute": float(np.mean([r["C_compute"] for r in rows if r["C_compute"] is not None])),
        "flops_total": float(np.mean([r["flops_total"] for r in rows])),
        "flops_gen": float(np.mean([r["flops_gen"] for r in rows])),
        "flops_ctrl": float(np.mean([r["flops_ctrl"] for r in rows])),
        "flops_search": float(np.mean([r.get("flops_search") or 0.0 for r in rows])),
        "mean_depth_turn": float(np.mean([d for r in rows for d in r["depths_per_turn"]])),
        "turns": float(np.mean([r["turns"] for r in rows])),
        "valid_rate": (sum(sum(r["valid"]) for r in rows) / max(1, sum(len(r["valid"]) for r in rows))),
        "per_turn_accuracy": (sum(bool(c) for r in rows for c in r["correct"]) /
                              max(1, sum(len(r["correct"]) for r in rows))),
    }
    for tt in TURN_TYPES:
        ds = [d for r in rows for d, t in zip(r["depths_per_turn"], r["turn_types"]) if t == tt]
        out[f"depth_{tt}"] = float(np.mean(ds)) if ds else None
    for k in range(max_turn_idx):
        ds = [r["depths_per_turn"][k] for r in rows if len(r["depths_per_turn"]) > k]
        if ds:
            out[f"depth_t{k}"] = float(np.mean(ds))
    if n_boot:
        rng = np.random.default_rng(0)
        s = np.array([r["solved"] for r in rows], float)
        bs = [s[rng.integers(0, len(s), len(s))].mean() for _ in range(n_boot)]
        out["success_lo"], out["success_hi"] = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
    return out


# --------------------------------------------------------------------------- curves
def _curve(points: Sequence[Tuple[float, float]]) -> Tuple[np.ndarray, np.ndarray]:
    """Monotone upper envelope (Pareto frontier) of (compute, success) points, sorted by compute."""
    pts = sorted(points)
    xs, ys = [], []
    best = -math.inf
    for x, y in pts:
        if y > best:
            xs.append(x)
            ys.append(y)
            best = y
    return np.array(xs, float), np.array(ys, float)


def success_at(points: Sequence[Tuple[float, float]], c: float) -> Optional[float]:
    """Success interpolated on the Pareto frontier at compute ``c``; None outside its range."""
    xs, ys = _curve(points)
    if len(xs) == 0 or c < xs[0] or c > xs[-1]:
        return None if len(xs) == 0 or c < xs[0] else float(ys[-1])
    return float(np.interp(c, xs, ys))


def compute_at(points: Sequence[Tuple[float, float]], target: float) -> Optional[float]:
    """Least compute at which the frontier reaches success ``target`` (linear interpolation); None if never."""
    xs, ys = _curve(points)
    if len(xs) == 0 or ys[-1] < target:
        return None
    k = int(np.argmax(ys >= target))
    if k == 0:
        return float(xs[0])
    x0, x1, y0, y1 = xs[k - 1], xs[k], ys[k - 1], ys[k]
    return float(x0 + (target - y0) * (x1 - x0) / (y1 - y0))


def pareto_area(points: Sequence[Tuple[float, float]], lo: float = 0.25, hi: float = 1.0) -> Optional[float]:
    """Area under the frontier (step-held beyond its last point, 0 before its first) over [lo, hi], / (hi − lo)."""
    xs, ys = _curve(points)
    if len(xs) == 0:
        return None
    grid = np.linspace(lo, hi, 301)
    vals = np.array([0.0 if g < xs[0] else (float(ys[-1]) if g > xs[-1] else float(np.interp(g, xs, ys)))
                     for g in grid])
    return float(np.trapz(vals, grid) / (hi - lo))
