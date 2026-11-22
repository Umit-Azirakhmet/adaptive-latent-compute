"""Sokoban as an :class:`alc.interfaces.env.Environment` with difficulty levels.

Protocol (kept from Task A, 01_common_setup §3.1/§4.2): text grid + legend, actions
Up/Down/Left/Right, assistant prefilled with ``<answer>``, stop at ``</answer>``, max 16
new tokens, **one action per turn**, success = upstream ``info["success"]``, −1 format
penalty for a turn with no valid action. Prompts come from :mod:`alc.sokoban.rollout`
(``build_messages``), unchanged, so every model and study sees identical prompts.

Levels (01_common_setup §3.1; frozen in ``configs/common/eval_splits.yaml``):

=========  ======  =====  ============  =========
Level      Grid    Boxes  search_depth  Max turns
=========  ======  =====  ============  =========
easy       6×6     1      10            10
medium     7×7     2      20            15
hard       8×8     2      30            20
=========  ======  =====  ============  =========

Instances whose BFS-optimal length exceeds the max turns, and seeds where RAGEN's room
generator fails and re-seeds with the per-process-randomized ``hash(str(seed))``, are
rejected (:class:`UnusableSeed`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

from alc.checker.sokoban_solver import (
    ACTION_NAMES,
    NAME_TO_ACTION,
    SokobanSolver,
    SokobanState,
    state_from_arrays,
)
from alc.interfaces.policy import Context, GenerationConfig
from alc.sokoban.ragen_import import load_sokoban_classes
from alc.sokoban.rollout import SIMPLE_SOKOBAN_INSTRUCTION, _user_obs, build_messages, parse_ragen_actions
from alc.turns.labeler import PrevTurn, sokoban_turn_type

ANSWER_PREFILL = "<answer>"
MAX_NEW_TOKENS = 16
FORMAT_PENALTY = -1.0


@dataclass(frozen=True)
class SokobanLevel:
    name: str
    dim_room: Tuple[int, int]
    num_boxes: int
    search_depth: int
    max_turns: int


LEVELS: Dict[str, SokobanLevel] = {
    "easy": SokobanLevel("easy", (6, 6), 1, 10, 10),
    "medium": SokobanLevel("medium", (7, 7), 2, 20, 15),
    "hard": SokobanLevel("hard", (8, 8), 2, 30, 20),
}


class UnusableSeed(ValueError):
    """Seed rejected: generator re-seeded non-reproducibly, or unsolvable within max turns."""


_ENV_CLS = None


def _env_class():
    """RAGEN SokobanEnv subclass that flags the non-reproducible re-seed fallback."""
    global _ENV_CLS
    if _ENV_CLS is None:
        SokobanEnv, _ = load_sokoban_classes()

        class _TrackedSokobanEnv(SokobanEnv):
            _depth = 0
            reseeded = False

            def reset(self, seed=None, mode=None):  # RAGEN recurses into self.reset on failure
                if self._depth == 0:
                    self.reseeded = False
                else:
                    self.reseeded = True
                self._depth += 1
                try:
                    return super().reset(seed=seed, mode=mode)
                finally:
                    self._depth -= 1

        _ENV_CLS = _TrackedSokobanEnv
    return _ENV_CLS


def make_level_env(level: SokobanLevel, max_steps: int = 100):
    _, SokobanEnvConfig = load_sokoban_classes()
    cfg = SokobanEnvConfig(
        dim_room=level.dim_room, num_boxes=level.num_boxes, max_steps=max_steps,
        search_depth=level.search_depth, render_mode="text", observation_format="grid",
    )
    return _env_class()(cfg)


def inspect_seed(seed: int, difficulty: str) -> Dict[str, Any]:
    """Generate an instance and report usability + its BFS-optimal length."""
    level = LEVELS[difficulty]
    env = make_level_env(level)
    obs = env.reset(seed=int(seed))
    solver = SokobanSolver(env.room_fixed, env.num_boxes)
    d = solver.distance(state_from_arrays(env.room_fixed, env.room_state))
    reseeded = bool(env.reseeded)
    env.close()
    usable = (not reseeded) and d is not None and 1 <= d <= level.max_turns
    return {"seed": int(seed), "difficulty": difficulty, "optimal_len": d, "reseeded": reseeded,
            "usable": usable, "obs": obs}


class SokobanTask:
    """One Sokoban episode at a time; implements :class:`alc.interfaces.env.Environment`."""

    name = "sokoban"

    def __init__(self, *, strict_seeds: bool = True, instruction: str = SIMPLE_SOKOBAN_INSTRUCTION,
                 max_new_tokens: int = MAX_NEW_TOKENS) -> None:
        self.strict_seeds = strict_seeds
        self.instruction = instruction
        self.max_new_tokens = max_new_tokens
        self._envs: Dict[str, Any] = {}
        self.env = None
        self.turn = 0
        self.max_turns = 0
        self.instance_id = ""
        self.difficulty: Optional[str] = None

    # ----------------------------------------------------------------- reset
    def reset(self, seed: Union[int, str], difficulty: Optional[str] = "easy") -> str:
        difficulty = difficulty or "easy"
        level = LEVELS[difficulty]
        if difficulty not in self._envs:
            self._envs[difficulty] = make_level_env(level)
        self.env = self._envs[difficulty]
        self.obs = self.env.reset(seed=int(seed))
        self.solver = SokobanSolver(self.env.room_fixed, self.env.num_boxes)
        self.state: SokobanState = state_from_arrays(self.env.room_fixed, self.env.room_state)
        self.optimal_len = self.solver.distance(self.state)
        if self.strict_seeds:
            if self.env.reseeded:
                raise UnusableSeed(f"seed {seed}: RAGEN generator re-seeded non-reproducibly")
            if self.optimal_len is None or not (1 <= self.optimal_len <= level.max_turns):
                raise UnusableSeed(f"seed {seed}: optimal length {self.optimal_len} not in 1..{level.max_turns}")
        self.level = level
        self.difficulty = difficulty
        self.seed = int(seed)
        self.instance_id = f"sokoban-{difficulty}-{int(seed)}"
        self.max_turns = level.max_turns
        self.turn = 0
        self.history: List[Dict[str, Any]] = []
        self.success = False
        self.done = False
        self._prev: Optional[PrevTurn] = None
        return self.obs

    # --------------------------------------------------------------- context
    def actions_left(self) -> int:
        return self.max_turns - self.turn

    def context(self) -> Context:
        msgs = build_messages(self.instruction, self.obs, self.history, enable_think=False,
                              actions_left=self.actions_left())
        return Context(messages=msgs, prefill=ANSWER_PREFILL, obs_text=self.obs)

    def gen_config(self) -> GenerationConfig:
        return GenerationConfig(max_new_tokens=self.max_new_tokens, do_sample=False, temperature=0.0,
                                stop_strings=["</answer>"])

    def current_turn_type(self) -> str:
        return sokoban_turn_type(self.solver, self.state, self.turn, self._prev)

    # ------------------------------------------------------------------ step
    def parse(self, action_text: str) -> Tuple[str, List[str]]:
        full = ANSWER_PREFILL + action_text
        if "</answer>" not in full.lower():
            full = full.rstrip() + "</answer>"
        return parse_ragen_actions(full, enable_think=False, max_actions_per_turn=1)

    def step(self, action_text: str):
        if self.done:
            raise RuntimeError("episode is done; call reset()")
        turn_type = self.current_turn_type()
        dist_before = self.solver.distance(self.state)
        optimal = [ACTION_NAMES[a] for a in self.solver.optimal_actions(self.state)]
        bot_before = self.solver.boxes_on_target(self.state)
        normalized, names = self.parse(action_text)
        obs_before = self.obs
        info: Dict[str, Any] = {"turn_type": turn_type, "optimal_actions": optimal, "dist_before": dist_before,
                                "difficulty": self.difficulty, "seed": self.seed}
        remaining = self.max_turns - self.turn
        if not names:
            reward = FORMAT_PENALTY
            info.update(valid=False, correct=False, correct_lenient=False, action=None, action_is_effective=False)
        else:
            a = NAME_TO_ACTION[names[0]]
            info["correct"] = self.solver.is_correct(self.state, a, mode="strict")
            info["correct_lenient"] = self.solver.is_correct(self.state, a, mode="lenient", remaining_turns=remaining)
            info["is_push"] = self.solver.is_push(self.state, a)
            self.obs, reward, _gym_done, env_info = self.env.step(a)
            self.state = state_from_arrays(self.env.room_fixed, self.env.room_state)
            self.success = bool(env_info.get("success", False))
            info.update(valid=True, action=names[0], action_is_effective=bool(env_info.get("action_is_effective")))
        info["dist_after"] = self.solver.distance(self.state)
        bot_after = self.solver.boxes_on_target(self.state)
        info["boxes_on_target_before"] = bot_before
        info["boxes_on_target_after"] = bot_after
        self._prev = PrevTurn(valid=info["valid"], correct=bool(info["correct"]),
                              boxes_on_target_before=bot_before, boxes_on_target_after=bot_after)
        self.history.append({"obs_before": obs_before, "llm_response": normalized, "llm_raw": action_text,
                             "action_names": names, "reward": reward, "info": info})
        self.turn += 1
        self.done = self.success or self.turn >= self.max_turns
        info["success"] = self.success
        return self.obs, float(reward), self.done, info

    # ---------------------------------------------------------- expert/perturb
    def apply_action_name(self, name: str):
        """Step with a clean action (expert / perturbation); returns ``step`` output."""
        return self.step(f"{name}</answer>")

    def close(self) -> None:
        for e in self._envs.values():
            e.close()
        self._envs.clear()
