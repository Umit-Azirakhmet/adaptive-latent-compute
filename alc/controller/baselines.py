"""Depth rules for the RQ3 harness (spec §5): fixed, uncertainty, label oracle, plus candidate checks
for the online oracle. The exit gate is an engine mode (``rollout.collect_controlled_episodes(gate=...)``),
and the learned controllers live in ``alc.controller.policy``.

A rule maps a :class:`TurnBatch` to integer depths in 1..4. ``needs_features`` tells the rollout to run
the loop-1 pass (and charge its FLOPs).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from alc.controller.features import Loop1Features

DEPTHS = (1, 2, 3, 4)


@dataclass
class TurnBatch:
    """One decision per row (live episode / cached state)."""

    features: Optional[Loop1Features]
    turn_idx: np.ndarray
    budget: np.ndarray                      # normalized remaining budget (RQ3: 1.0, DECISIONS R6)
    role: np.ndarray                        # role ids (RQ3: 0 = single)
    state_hash: Optional[List[str]] = None  # cached states only
    meta: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(len(self.turn_idx))


@dataclass
class DepthChoice:
    depths: np.ndarray
    logp: Optional[np.ndarray] = None
    probs: Optional[np.ndarray] = None  # [B, 4]


class FixedDepth:
    needs_features = False

    def __init__(self, d: int) -> None:
        if d not in DEPTHS:
            raise ValueError(f"depth must be in 1..4, got {d}")
        self.d = int(d)
        self.name = f"fixed_d{d}"

    def choose(self, batch: TurnBatch) -> DepthChoice:
        return DepthChoice(np.full(len(batch), self.d, np.int64))


class UncertaintyRule:
    reuse_ok = False  # needs the loop-1 next-token entropy, which the reuse path does not produce
    """Loop-1 next-token entropy → depth: d = 1 + #{cutpoints c : entropy > c} (spec §5).

    Higher uncertainty → more depth. ``cutpoints`` are 3 non-decreasing values.
    """

    needs_features = True

    def __init__(self, cutpoints: Sequence[float], name: Optional[str] = None, signal: str = "entropy") -> None:
        c = [float(x) for x in cutpoints]
        if len(c) != 3 or c != sorted(c):
            raise ValueError(f"need 3 non-decreasing cutpoints, got {c}")
        if signal not in ("entropy", "neg_maxprob"):
            raise ValueError(signal)
        self.cutpoints, self.signal = c, signal
        self.name = name or "uncertainty"

    def score(self, f: Loop1Features) -> np.ndarray:
        return f.entropy if self.signal == "entropy" else -f.maxprob

    def choose(self, batch: TurnBatch) -> DepthChoice:
        if batch.features is None:
            raise ValueError("uncertainty rule needs loop-1 features")
        s = self.score(batch.features)
        return DepthChoice(1 + (s[:, None] > np.array(self.cutpoints)[None, :]).sum(1).astype(np.int64))

    def to_dict(self) -> Dict[str, Any]:
        return {"cutpoints": self.cutpoints, "signal": self.signal, "name": self.name}


def fit_cutpoints(scores: np.ndarray, mix: Sequence[float]) -> List[float]:
    """Quantile cutpoints so that the fraction of states at depth 1..4 is ``mix`` (sums to 1)."""
    m = np.asarray(mix, float)
    if m.shape != (4,) or (m < 0).any() or abs(m.sum() - 1) > 1e-6:
        raise ValueError(f"mix must be 4 non-negative fractions summing to 1, got {mix}")
    q = np.cumsum(m)[:3]
    return [float(np.quantile(scores, min(max(x, 0.0), 1.0))) for x in q]


def mix_for_mean_depth(target: float) -> List[float]:
    """A two-level depth mix with the given mean depth (adjacent depths only), e.g. 2.5 → 50% d2, 50% d3."""
    if not 1.0 <= target <= 4.0:
        raise ValueError(target)
    lo = min(int(np.floor(target)), 3)
    w_hi = target - lo
    mix = [0.0] * 4
    mix[lo - 1] += 1 - w_hi
    mix[lo] += w_hi
    return mix


class LabelOracle:
    """State-level oracle: smallest correct depth from the labels; ``none`` → ``none_depth`` (4)."""

    needs_features = False

    def __init__(self, labels: Dict[str, Dict[str, Any]], none_depth: int = 4) -> None:
        self.labels, self.none_depth = labels, int(none_depth)
        self.name = "oracle"

    def choose(self, batch: TurnBatch) -> DepthChoice:
        if batch.state_hash is None:
            raise ValueError("the label oracle needs state hashes (cached states)")
        d = [self.labels[h]["oracle_depth"] for h in batch.state_hash]
        return DepthChoice(np.array([self.none_depth if x == "none" else int(x) for x in d], np.int64))


def load_labels(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["state_hash"]] = r
    return out


# ------------------------------------------------------------------ online oracle candidate checks
def candidate_correct(env: Any, action_text: str) -> bool:
    """Would ``action_text`` be a correct action (strict checker, 01 §6) in the env's current state?

    Does not step or mutate the env.
    """
    if hasattr(env, "solver"):  # Sokoban
        from alc.checker.sokoban_solver import NAME_TO_ACTION

        _, names = env.parse(action_text)
        return bool(names) and bool(env.solver.is_correct(env.state, NAME_TO_ACTION[names[0]], mode="strict"))
    from alc.nestful.format_utils import parse_interactive_object

    _, parsed = parse_interactive_object(action_text)
    return parsed is not None and bool(env.checker.is_correct(env.state, parsed, mode="strict"))
