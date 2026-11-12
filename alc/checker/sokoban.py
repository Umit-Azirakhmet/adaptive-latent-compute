"""Sokoban per-turn checker, reference paths and perturbed (recovery) states (01 §5–6).

State for the checker = :class:`SokobanCheckState` (solver + dynamic state + turns left).
* strict (main metric): the move is on some optimal path (distance-to-solve drops by 1);
* lenient (appendix): the puzzle stays solvable within the remaining turns.

Perturbation: at a random step of the reference path, apply one valid (the player
actually moves), non-optimal, non-deadlocking move that keeps the puzzle solvable within
the turns left. The next turn is a *recovery* turn.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

from alc.checker.sokoban_solver import ACTION_NAMES, ACTIONS, NAME_TO_ACTION, SokobanSolver, SokobanState
from alc.interfaces.checker import PerturbedState, ReferenceStep
from alc.turns.labeler import PrevTurn, sokoban_turn_type

Instance = Tuple[int, str]  # (seed, difficulty)


@dataclass
class SokobanCheckState:
    solver: SokobanSolver
    state: SokobanState
    remaining_turns: Optional[int] = None


def _action_id(action: Union[int, str]) -> int:
    return action if isinstance(action, int) else NAME_TO_ACTION[action]


class SokobanChecker:
    """:class:`alc.interfaces.checker.Checker` for Sokoban."""

    def is_correct(self, state: SokobanCheckState, action: Union[int, str], *, mode: str = "strict") -> bool:
        return state.solver.is_correct(state.state, _action_id(action), mode=mode, remaining_turns=state.remaining_turns)

    def _start(self, instance: Instance):
        from alc.sokoban.env import LEVELS, SokobanTask

        seed, diff = instance
        env = SokobanTask()
        env.reset(seed, diff)
        return env.solver, env.state, LEVELS[diff].max_turns, env

    def _walk(self, solver: SokobanSolver, s: SokobanState, start_turn: int, max_turns: int,
              prev: Optional[PrevTurn]) -> List[ReferenceStep]:
        steps: List[ReferenceStep] = []
        t = start_turn
        while solver.distance(s):
            a = solver.optimal_actions(s)[0]
            tt = sokoban_turn_type(solver, s, t, prev)
            steps.append(ReferenceStep(turn_idx=t, state=s, action=ACTION_NAMES[a], turn_type=tt, meta={
                "distance": solver.distance(s), "optimal_actions": [ACTION_NAMES[x] for x in solver.optimal_actions(s)],
                "push_near_wall": solver.push_near_wall(s, a), "remaining_turns": max_turns - t}))
            ns, _, _ = solver.step(s, a)
            prev = PrevTurn(True, True, solver.boxes_on_target(s), solver.boxes_on_target(ns))
            s, t = ns, t + 1
        return steps

    def reference_path(self, instance: Instance) -> List[ReferenceStep]:
        solver, s, max_turns, env = self._start(instance)
        env.close()
        return self._walk(solver, s, 0, max_turns, None)

    def recovery_moves(self, solver: SokobanSolver, s: SokobanState, turns_left_after: int) -> List[int]:
        """Valid, non-optimal moves that keep the puzzle solvable in ``turns_left_after`` turns."""
        opt = set(solver.optimal_actions(s))
        out = []
        for a in ACTIONS:
            ns, moved, _ = solver.step(s, a)
            d = solver.distance(ns)
            if moved and a not in opt and d is not None and d <= turns_left_after:
                out.append(a)
        return out

    def perturbed_states(self, instance: Instance, n: int = 1, seed: Optional[int] = None) -> List[PerturbedState]:
        rng = random.Random(seed)
        solver, _, max_turns, env = self._start(instance)
        env.close()
        ref = self.reference_path(instance)
        positions = list(range(len(ref)))
        rng.shuffle(positions)
        out: List[PerturbedState] = []
        for k in positions:
            s = ref[k].state
            cands = self.recovery_moves(solver, s, max_turns - (k + 1))
            if not cands:
                continue
            a = rng.choice(cands)
            ns, _, _ = solver.step(s, a)
            out.append(PerturbedState(
                instance_id=f"sokoban-{instance[1]}-{instance[0]}", turn_idx=k + 1,
                state=SokobanCheckState(solver, ns, max_turns - (k + 1)),
                mistake={"at_turn": k, "action": ACTION_NAMES[a], "distance_after": solver.distance(ns),
                         "distance_before": solver.distance(s)},
                history=ref[:k] + [ReferenceStep(k, s, ACTION_NAMES[a], ref[k].turn_type, {"mistake": True})],
            ))
            if len(out) >= n:
                break
        return out
