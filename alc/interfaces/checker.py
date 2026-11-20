"""Per-turn correctness checker interface (master plan §4; 01_common_setup §5–6).

Implemented by :class:`alc.checker.sokoban.SokobanChecker` and
:class:`alc.checker.nestful.NestfulChecker`. Used by RQ1 (per-turn accuracy, oracle
depth labels), RQ3 (controller evaluation) and RQ4 (validator).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable


@dataclass
class ReferenceStep:
    """One state on an expert path.

    Attributes:
        turn_idx: 0-based turn index.
        state: env-specific state (Sokoban: :class:`alc.checker.sokoban_solver.SokobanState`;
            NESTful: :class:`alc.checker.nestful.NestfulState`).
        action: the expert action (Sokoban: ``"Up"`` …; NESTful: a gold call dict or
            ``{"final_answer": …}``).
        turn_type: §5 label of ``state``.
        meta: extra info (e.g. remaining optimal distance, optimal-move set).
    """

    turn_idx: int
    state: Any
    action: Any
    turn_type: str
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PerturbedState:
    """A recovery state: the expert path with one injected mistake (§5).

    ``history`` holds the steps up to and including the mistake; ``state`` is the state
    after it (the model must recover from here); ``mistake`` describes the injection.
    """

    instance_id: str
    turn_idx: int
    state: Any
    mistake: Dict[str, Any]
    history: List[ReferenceStep] = field(default_factory=list)


@runtime_checkable
class Checker(Protocol):
    def is_correct(self, state: Any, action: Any, *, mode: str = "strict") -> bool:
        """Is ``action`` correct in ``state``? Sokoban: ``mode`` ∈ {strict, lenient};
        NESTful: matches the next gold call (or the gold answer)."""
        ...

    def reference_path(self, instance: Any) -> List[ReferenceStep]:
        """The expert path for an instance (Sokoban seed / NESTful sample)."""
        ...

    def perturbed_states(self, instance: Any, n: int = 1, seed: Optional[int] = None) -> List[PerturbedState]:
        """Up to ``n`` recovery states for an instance, reproducible given ``seed``."""
        ...
