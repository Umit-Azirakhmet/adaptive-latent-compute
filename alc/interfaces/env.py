"""Environment interface (master plan §4, Gate G0).

Implemented by :class:`alc.sokoban.env.SokobanTask` and
:class:`alc.nestful.env.NestfulInteractiveTask`. One action per turn.

Typical rollout (identical for every model and study)::

    obs = env.reset(seed, difficulty)
    while not done:
        ctx = env.context()                         # prompt for this turn (§4.2 format)
        res = engine.generate(ctx, env.gen_config(), depth=d_t)
        obs, reward, done, info = env.step(res.text)  # res.text excludes the prefill

``info`` always contains :data:`REQUIRED_INFO_KEYS`:

* ``valid`` (bool): the turn produced a parseable, legal action (valid-format rate).
* ``success`` (bool): the episode is solved (Sokoban: upstream ``info["success"]``;
  NESTful: correct executed final answer via ``answers_match``).
* ``turn_type`` (str): label of the state the action was taken in, one of
  :data:`TURN_TYPES` (01_common_setup §5).

and usually also ``correct`` (per-turn checker verdict, strict) plus env-specific keys.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, Tuple, Union, runtime_checkable

from alc.interfaces.policy import Context, GenerationConfig

REQUIRED_INFO_KEYS = ("valid", "success", "turn_type")
TURN_TYPES = ("planning", "dependency", "routine", "recovery")
DIFFICULTIES = {
    "sokoban": ("easy", "medium", "hard"),
    "nestful": ("2", "3", "4+"),
}

StepResult = Tuple[str, float, bool, Dict[str, Any]]


@runtime_checkable
class Environment(Protocol):
    """A multi-turn task instance.

    Attributes:
        name: ``"sokoban"`` | ``"nestful_interactive"``.
        max_turns: episode turn cap for the current instance.
        turn: number of turns taken so far.
        instance_id: stable id of the current instance (seed or NESTful sample_id).
        difficulty: difficulty bucket of the current instance.
    """

    name: str
    max_turns: int
    turn: int
    instance_id: str
    difficulty: Optional[str]

    def reset(self, seed: Union[int, str], difficulty: Optional[str] = None) -> str:
        """Start an episode. ``seed``: Sokoban seed (int) or NESTful sample_id/index.
        Returns the first observation text."""
        ...

    def step(self, action_text: str) -> StepResult:
        """Apply one model turn. ``action_text`` is the generated text *without* the
        prefill. Returns ``(obs, reward, done, info)``; see module docstring for ``info``."""
        ...

    def context(self) -> Context:
        """The prompt for the next turn (system + history + current observation + prefill)."""
        ...

    def gen_config(self) -> GenerationConfig:
        """Env-default decoding (token cap, stops). Callers may merge overrides."""
        ...


def check_info(info: Dict[str, Any]) -> None:
    """Raise if ``info`` misses a required key or has an unknown turn type."""
    missing = [k for k in REQUIRED_INFO_KEYS if k not in info]
    if missing:
        raise KeyError(f"step info missing {missing}")
    if info["turn_type"] not in TURN_TYPES:
        raise ValueError(f"unknown turn_type {info['turn_type']!r}")
