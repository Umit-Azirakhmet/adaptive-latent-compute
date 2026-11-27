"""Role prompts for the Sokoban team (RQ4 spec §2), adapted to a backbone SFT'd only to emit moves (DECISIONS M1, M2).

* **Executor**: exactly the single-agent prompt (``SokobanTask.context()``), plus, in its last user message, the planner's
  suggested moves and any validator rejection. Output: one move in ``<answer>…</answer>`` (as in RQ1-RQ3).
* **Planner**: the current board only; asked for its next (up to) three moves joined by ``||``, the format the SFT model's
  instruction already contains. Output parsed with the same RAGEN parser (up to 3 moves).
* **Validator**: the current board and the proposed move; a forced choice between ``APPROVE`` and ``REJECT``, read out by
  comparing the log-probabilities of the two continuations at the chosen depth (always parseable).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from alc.interfaces.policy import Context, GenerationConfig
from alc.sokoban.env import ANSWER_PREFILL
from alc.sokoban.rollout import GRID_LEGEND, SIMPLE_SOKOBAN_INSTRUCTION, parse_ragen_actions

ROLES = {"single": 0, "planner": 1, "executor": 2, "validator": 3}
VERDICTS = ("APPROVE", "REJECT")

PLANNER_INSTRUCTION = SIMPLE_SOKOBAN_INSTRUCTION.replace(
    "Format: put ONE action inside <answer>...</answer> (or two joined by ||).",
    "You are the PLANNER of a team. Give the next THREE moves of your plan, joined by ||.\n"
    "Format: <answer>Move || Move || Move</answer>",
).replace(
    "Format demos only (NOT solutions): <answer>Up</answer> <answer>Down</answer> <answer>Left</answer> <answer>Right</answer>.\n",
    "",
).replace(
    "Read the CURRENT grid and pick the correct direction. No explanations.",
    "Example format (NOT a solution): <answer>Up || Right || Right</answer>. No explanations.",
)

VALIDATOR_INSTRUCTION = (
    "You are the VALIDATOR of a team solving the Sokoban puzzle.\n"
    "The player must push all boxes onto targets. A box can only be pushed, never pulled; a box pushed into a corner "
    "or against a wall away from targets can never be moved to a target again.\n"
    "Grid legend: #=wall, _=empty, O=target, X=box, √=box on target, P=player, S=player on target.\n"
    "A teammate proposes the next move. Answer APPROVE if the move helps bring a box onto a target. "
    "Answer REJECT if it pushes a box where it gets stuck, bumps into a wall, or walks away from the boxes.\n"
    "Format: <answer>APPROVE</answer> or <answer>REJECT</answer>. No explanations."
)


def _board_text(obs: str, actions_left: Optional[int]) -> str:
    left = "" if actions_left is None else f"\nActions left this episode: {actions_left}."
    return f"Current state:\n{obs}\n{GRID_LEGEND}{left}"


def planner_context(obs: str, actions_left: Optional[int]) -> Context:
    msgs = [{"role": "system", "content": f"You're a helpful assistant. {PLANNER_INSTRUCTION}\n"
                                          "Respond with EXACTLY this format and no other text: <answer> [your answer] </answer>"},
            {"role": "user", "content": _board_text(obs, actions_left)}]
    return Context(messages=msgs, prefill=ANSWER_PREFILL, obs_text=msgs[-1]["content"])


def executor_context(base: Context, plan: Sequence[str], rejected: Sequence[str]) -> Context:
    """The single-agent context with the plan and rejections appended to its last user message."""
    msgs = [dict(m) for m in (base.messages or [])]
    extra = ""
    if plan:
        extra += "\nPlan from the planner: " + " || ".join(plan) + "."
    if rejected:
        extra += "\nThe validator rejected: " + ", ".join(rejected) + ". Choose a different move."
    if extra:
        msgs[-1]["content"] = msgs[-1]["content"] + extra
    return Context(messages=msgs, prefill=base.prefill, obs_text=msgs[-1]["content"])


def validator_context(obs: str, actions_left: Optional[int], move: str) -> Context:
    msgs = [{"role": "system", "content": f"You're a helpful assistant. {VALIDATOR_INSTRUCTION}"},
            {"role": "user", "content": _board_text(obs, actions_left) + f"\nProposed move: {move}."}]
    return Context(messages=msgs, prefill=ANSWER_PREFILL, obs_text=msgs[-1]["content"])


def verdict_continuations() -> List[str]:
    return [f"{v}</answer>" for v in VERDICTS]


def planner_gen_config() -> GenerationConfig:
    return GenerationConfig(max_new_tokens=24, do_sample=False, temperature=0.0, stop_strings=["</answer>"],
                            stop_on_turn_end=True)


def parse_plan(text: str, max_moves: int = 3) -> List[str]:
    full = ANSWER_PREFILL + text
    if "</answer>" not in full.lower():
        full = full.rstrip() + "</answer>"
    _, names = parse_ragen_actions(full, enable_think=False, max_actions_per_turn=max_moves)
    return list(names)


def parse_move(text: str) -> Optional[str]:
    m = parse_plan(text, 1)
    return m[0] if m else None
