"""Exact Sokoban solver (promoted from the BFS oracle in ``scripts/diagnose_sokoban.py``).

Provides SFT expert trajectories, reference paths, the optimal-move set per state, and
the strict / lenient per-turn checks (01_common_setup §3.1, §6).

Dynamics replicate ``gym_sokoban`` push actions 1–4 (``Up/Down/Left/Right``), which RAGEN
uses: moving into a wall is a no-op; moving into a box pushes it if the cell beyond is
free (not wall, not box), otherwise a no-op. The puzzle is solved when every box is on a
target (``info["success"]``).

Instead of a forward BFS per query (the Task A oracle), :class:`SokobanSolver` runs one
**reverse BFS from all solved states** (reverse moves = walk back / pull a box), which
gives the exact distance-to-solve for every state of the room in a single pass; every
later query (any state, including off-path or perturbed ones) is a dict lookup.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

ACTIONS = (1, 2, 3, 4)
ACTION_NAMES = {1: "Up", 2: "Down", 3: "Left", 4: "Right"}
NAME_TO_ACTION = {v: k for k, v in ACTION_NAMES.items()}
DELTAS = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}

# gym_sokoban cell codes
WALL, EMPTY, TARGET, BOX_ON_TARGET, BOX, PLAYER = 0, 1, 2, 3, 4, 5


@dataclass(frozen=True)
class SokobanState:
    """Dynamic part of a Sokoban state (the room layout lives in the solver)."""

    player: Tuple[int, int]
    boxes: FrozenSet[Tuple[int, int]]

    def key(self) -> Tuple[Tuple[int, int], Tuple[Tuple[int, int], ...]]:
        return self.player, tuple(sorted(self.boxes))


def state_from_arrays(room_fixed: np.ndarray, room_state: np.ndarray) -> SokobanState:
    player = tuple(int(x) for x in np.argwhere(room_state == PLAYER)[0])
    boxes = frozenset(tuple(int(x) for x in p) for p in np.argwhere((room_state == BOX) | (room_state == BOX_ON_TARGET)))
    return SokobanState(player=player, boxes=boxes)  # type: ignore[arg-type]


class SokobanSolver:
    """All-states distance-to-solve for one room layout."""

    def __init__(self, room_fixed: np.ndarray, num_boxes: int, max_states: int = 3_000_000) -> None:
        self.room_fixed = np.array(room_fixed)
        self.shape = self.room_fixed.shape
        self.num_boxes = int(num_boxes)
        self.floor: Set[Tuple[int, int]] = {
            (int(r), int(c)) for r, c in np.argwhere(self.room_fixed != WALL)
        }
        self.targets: FrozenSet[Tuple[int, int]] = frozenset(
            (int(r), int(c)) for r, c in np.argwhere(self.room_fixed == TARGET)
        )
        self.max_states = max_states
        self._dist: Dict[Tuple, int] = {}
        self._build()

    # ---------------------------------------------------------------- dynamics
    def step(self, s: SokobanState, action: int) -> Tuple[SokobanState, bool, bool]:
        """Forward move. Returns ``(next_state, moved, pushed)``."""
        dr, dc = DELTAS[action]
        nxt = (s.player[0] + dr, s.player[1] + dc)
        if nxt not in self.floor:
            return s, False, False
        if nxt in s.boxes:
            beyond = (nxt[0] + dr, nxt[1] + dc)
            if beyond not in self.floor or beyond in s.boxes:
                return s, False, False
            boxes = (s.boxes - {nxt}) | {beyond}
            return SokobanState(nxt, frozenset(boxes)), True, True
        return SokobanState(nxt, s.boxes), True, False

    def is_solved(self, s: SokobanState) -> bool:
        return len(s.boxes & self.targets) == self.num_boxes  # == gym boxes_on_target == num_boxes

    def boxes_on_target(self, s: SokobanState) -> int:
        return len(s.boxes & self.targets)

    # ------------------------------------------------------------- reverse BFS
    def _build(self) -> None:
        if len(self.targets) < self.num_boxes:
            return
        from itertools import combinations

        q: deque = deque()
        for goal_boxes in combinations(sorted(self.targets), self.num_boxes):
            gb = frozenset(goal_boxes)
            for p in self.floor - gb:
                k = (p, tuple(sorted(gb)))
                if k not in self._dist:
                    self._dist[k] = 0
                    q.append((p, gb))
        while q:
            p, boxes = q.popleft()
            d = self._dist[(p, tuple(sorted(boxes)))]
            for dr, dc in DELTAS.values():
                back = (p[0] - dr, p[1] - dc)  # where the player stood before moving +d
                if back not in self.floor or back in boxes:
                    continue
                cands = [boxes]
                front = (p[0] + dr, p[1] + dc)
                if front in boxes:  # reverse of a push: the box was at p, now at front
                    cands.append((boxes - {front}) | {p})
                for nb in cands:
                    k = (back, tuple(sorted(nb)))
                    if k not in self._dist:
                        self._dist[k] = d + 1
                        if len(self._dist) > self.max_states:
                            raise RuntimeError("Sokoban state space exceeds max_states")
                        q.append((back, frozenset(nb)))

    # ----------------------------------------------------------------- queries
    def distance(self, s: SokobanState) -> Optional[int]:
        """Exact minimum number of moves to solve, or ``None`` if unsolvable (deadlock)."""
        return self._dist.get(s.key())

    def optimal_actions(self, s: SokobanState) -> List[int]:
        """Actions on some optimal path (distance drops by exactly 1)."""
        d = self.distance(s)
        if d is None or d == 0:
            return []
        out = []
        for a in ACTIONS:
            ns, moved, _ = self.step(s, a)
            if moved and self.distance(ns) == d - 1:
                out.append(a)
        return out

    def is_push(self, s: SokobanState, action: int) -> bool:
        return self.step(s, action)[2]

    def is_correct(self, s: SokobanState, action: int, *, mode: str = "strict",
                   remaining_turns: Optional[int] = None) -> bool:
        """strict: action is on an optimal path. lenient: still solvable within the turns left
        after this one (``remaining_turns`` counts this turn; None = unbounded)."""
        if mode == "strict":
            return action in self.optimal_actions(s)
        if mode == "lenient":
            ns, _, _ = self.step(s, action)
            d = self.distance(ns)
            if d is None:
                return False
            return remaining_turns is None or d <= remaining_turns - 1
        raise ValueError(f"unknown mode {mode!r}")

    def solve(self, s: SokobanState) -> Optional[List[int]]:
        """One optimal action sequence (deterministic: lowest action id among optimal moves)."""
        if self.distance(s) is None:
            return None
        path: List[int] = []
        while self.distance(s):
            a = self.optimal_actions(s)[0]
            path.append(a)
            s, _, _ = self.step(s, a)
        return path

    def push_near_wall(self, s: SokobanState, action: int) -> bool:
        """Does the push put the box next to a wall (the 'especially' case of §5)?"""
        ns, _, pushed = self.step(s, action)
        if not pushed:
            return False
        moved_box = next(iter(ns.boxes - s.boxes))
        return any((moved_box[0] + dr, moved_box[1] + dc) not in self.floor for dr, dc in DELTAS.values())

    def render(self, s: SokobanState) -> str:
        """Same text grid as RAGEN (``#_O√XPS``)."""
        lookup = {WALL: "#", EMPTY: "_", TARGET: "O"}
        rows = []
        for r in range(self.shape[0]):
            row = []
            for c in range(self.shape[1]):
                cell = (r, c)
                on_t = cell in self.targets
                if cell == s.player:
                    row.append("S" if on_t else "P")
                elif cell in s.boxes:
                    row.append("√" if on_t else "X")
                else:
                    row.append(lookup[int(self.room_fixed[r, c])] if int(self.room_fixed[r, c]) in lookup else "_")
            rows.append("".join(row))
        return "\n".join(rows)


def solver_for_env(env) -> Tuple[SokobanSolver, SokobanState]:
    """Build a solver + start state from a reset RAGEN ``SokobanEnv``."""
    solver = SokobanSolver(env.room_fixed, env.num_boxes)
    return solver, state_from_arrays(env.room_fixed, env.room_state)
