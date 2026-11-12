"""Turn-type labeler (01_common_setup §5).

=============  ==========================================================  =====================================================
Turn type      Sokoban                                                     NESTful (interactive)
=============  ==========================================================  =====================================================
planning       first turn, or first move after a box reached a target      first call of the episode
dependency     an optimal move is a push                                   the call's arguments use an earlier call's output
routine        walking: no push among the optimal moves                    independent call; final answer that is a direct copy
recovery       turn after an invalid or non-optimal move                   turn after a tool error or wrong output
=============  ==========================================================  =====================================================

A state can match several rules. Priority (see DECISIONS.md D10):
**recovery > planning > dependency > routine** — history-based labels first, because
recovery turns never occur on expert paths and are the rarest.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

PLANNING, DEPENDENCY, ROUTINE, RECOVERY = "planning", "dependency", "routine", "recovery"
_REF = re.compile(r"\$var_?\d+(\.[^$]+)?\$?")


@dataclass
class PrevTurn:
    """What happened on the previous turn (input to the labeler)."""

    valid: bool
    correct: bool                       # strict checker verdict (Sokoban) / matched gold & ok (NESTful)
    boxes_on_target_before: int = 0
    boxes_on_target_after: int = 0
    tool_error: bool = False            # NESTful: the call raised / timed out / protocol error
    wrong_output: bool = False          # NESTful: executed fine but not the gold call's output


def sokoban_turn_type(solver: Any, state: Any, turn_idx: int, prev: Optional[PrevTurn]) -> str:
    if prev is not None and (not prev.valid or not prev.correct):
        return RECOVERY
    if turn_idx == 0 or prev is None:
        return PLANNING
    if prev.boxes_on_target_after > prev.boxes_on_target_before and not solver.is_solved(state):
        return PLANNING
    if any(solver.is_push(state, a) for a in solver.optimal_actions(state)):
        return DEPENDENCY
    return ROUTINE


def uses_reference(value: Any) -> bool:
    """Does an argument value reference an earlier call (``$var_k.field$``)?"""
    if isinstance(value, str):
        return bool(_REF.search(value))
    if isinstance(value, dict):
        return any(uses_reference(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(uses_reference(v) for v in value)
    return False


def nestful_turn_type(
    expected_action: Dict[str, Any],
    turn_idx: int,
    prev: Optional[PrevTurn],
    *,
    prior_results: Sequence[Any] = (),
) -> str:
    """Label the turn whose expected (gold) action is ``expected_action``.

    ``expected_action`` is a gold call ``{"name","arguments","label"}`` or
    ``{"final_answer": v}``. ``prior_results`` are the outputs of the calls so far (used to
    decide whether a final answer is a direct copy).
    """
    if prev is not None and (prev.tool_error or prev.wrong_output or not prev.valid):
        return RECOVERY
    if turn_idx == 0 or prev is None:
        return PLANNING
    if "final_answer" in expected_action:
        from alc.nestful.interactive import answers_match

        v = expected_action["final_answer"]
        return ROUTINE if any(answers_match(r, v) for r in prior_results) else DEPENDENCY
    if uses_reference(expected_action.get("arguments", {})):
        return DEPENDENCY
    return ROUTINE
