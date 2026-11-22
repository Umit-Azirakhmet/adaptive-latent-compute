"""Episode rewards for RL (RQ2.1 §3). RQ2.2 uses exactly the same functions and values.

Rewards are recomputed from the per-turn env ``info`` dicts, so they don't depend on the
env's own per-step reward (e.g. RAGEN's −1 format penalty is *not* used here). Every
component is returned separately so it can be logged.

Sokoban
    solved +1.0 · box newly on a target +0.1 (−0.1 per box pushed off) · each valid move −0.01
    · invalid / unparseable action −0.1 (instead of the move cost)
NESTful (interactive protocol of ``alc/nestful/interactive.py`` plus partial credit)
    correct executed final answer +1.0 (wrong: 0) · each tool call that matches the next gold
    call (checker §6) +0.2/n_gold, capped at +0.2 total · tool error or parse error −0.1 ·
    ``final_answer`` before any successful call −0.2 · no final answer within max turns: 0
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from alc.interfaces.trainer import Episode

SOKOBAN_DEFAULTS = {"solved": 1.0, "box_on_target": 0.1, "box_off_target": -0.1, "move": -0.01, "invalid": -0.1}
NESTFUL_DEFAULTS = {"final_correct": 1.0, "final_wrong": 0.0, "call_credit_total": 0.2, "error": -0.1,
                    "premature_final": -0.2, "no_final": 0.0}


class SokobanReward:
    name = "sokoban"

    def __init__(self, values: Optional[Dict[str, float]] = None) -> None:
        unknown = set(values or {}) - set(SOKOBAN_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown Sokoban reward keys {sorted(unknown)}")
        self.v = {**SOKOBAN_DEFAULTS, **(values or {})}

    def __call__(self, episode: Episode) -> Tuple[float, Dict[str, float]]:
        c = {"solved": 0.0, "boxes": 0.0, "moves": 0.0, "invalid": 0.0}
        for t in episode.turns:
            info = t.info
            if not info.get("valid"):
                c["invalid"] += self.v["invalid"]
                continue
            c["moves"] += self.v["move"]
            delta = int(info.get("boxes_on_target_after", 0)) - int(info.get("boxes_on_target_before", 0))
            if delta > 0:
                c["boxes"] += self.v["box_on_target"] * delta
            elif delta < 0:
                c["boxes"] += self.v["box_off_target"] * (-delta)
        if episode.turns and episode.turns[-1].info.get("success"):
            c["solved"] = self.v["solved"]
        return sum(c.values()), c


class NestfulReward:
    name = "nestful"

    def __init__(self, values: Optional[Dict[str, float]] = None) -> None:
        unknown = set(values or {}) - set(NESTFUL_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown NESTful reward keys {sorted(unknown)}")
        self.v = {**NESTFUL_DEFAULTS, **(values or {})}

    @staticmethod
    def _status(info: Dict[str, Any]) -> Optional[str]:
        fb = info.get("feedback")
        return fb.get("status") if isinstance(fb, dict) else None

    def __call__(self, episode: Episode) -> Tuple[float, Dict[str, float]]:
        n_gold = int(episode.meta.get("n_gold") or 0)
        c = {"final": 0.0, "calls": 0.0, "errors": 0.0, "protocol": 0.0}
        n_correct = 0
        finished = False
        for t in episode.turns:
            info = t.info
            kind, status = info.get("kind"), self._status(info)
            if kind == "tool_call":
                if status == "error":
                    c["errors"] += self.v["error"]
                elif status == "ok" and info.get("correct"):
                    n_correct += 1
            elif kind == "final_answer":
                if status == "protocol_error":
                    c["protocol"] += self.v["premature_final"]
                else:
                    finished = True
                    c["final"] = self.v["final_correct"] if info.get("success") else self.v["final_wrong"]
            else:  # parse_error / other (e.g. missing label)
                c["errors"] += self.v["error"]
        if n_gold > 0:
            c["calls"] = min(self.v["call_credit_total"], self.v["call_credit_total"] * n_correct / n_gold)
        if not finished:
            c["final"] = self.v["no_final"]
        return sum(c.values()), c


def make_reward_fn(env: str, values: Optional[Dict[str, float]] = None):
    if env == "sokoban":
        return SokobanReward(values)
    if env in ("nestful", "nestful_interactive"):
        return NestfulReward(values)
    raise ValueError(f"no reward function for env {env!r}")
