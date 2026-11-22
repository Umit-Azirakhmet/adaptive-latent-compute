"""RL trainer interface (master plan §4, Gate G0). Built against by Vlad (``alc/rl/``).

Fairness rule: Qwen GRPO and Ouro GRPO use the same trainer, rewards, data and
hyperparameters; RLTT only swaps the :class:`LossFn` plug-in.

Data flow::

    episodes = trainer.rollout(env_factory, instances)            # uses PolicyEngine.generate
    rewards  = [reward_fn(ep) for ep in episodes]                  # RewardFn
    batch    = RolloutBatch(episodes, advantages=group_norm(...))
    loss, m  = loss_fn(policy, batch)                              # LossFn: GRPO default, RLTT plug-in
    loss.backward(); optimizer.step()

Old log-probs are stored per turn at rollout time (``TurnSample.old_logprobs`` and,
for RLTT, ``old_logprobs_per_loop`` from ``PolicyEngine.logprobs(..., per_loop=True)``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

from alc.interfaces.env import Environment
from alc.interfaces.policy import Context, PolicyEngine


@dataclass
class TurnSample:
    """One generated turn inside an episode.

    Attributes:
        context: the exact prompt used (re-encoded each turn).
        action_ids: generated token ids (the tokens the loss is computed on).
        action_text: decoded action (without prefill).
        depth: loops used for this turn (Ouro; 1 for dense).
        old_logprobs: ``[T]`` final-loop log-probs at rollout time (detached).
        old_logprobs_per_loop: ``[depth, T]`` per-loop log-probs (RLTT), else ``None``.
        reward: per-turn reward component(s) summed (e.g. format penalty).
        info: the env ``info`` dict of this turn (valid, success, turn_type, ...).
        prompt_ids: the exact prompt token ids (incl. prefill) the action was sampled
            from; lets the loss skip re-tokenizing ``context``.
        ref_logprobs: ``[T]`` reference-policy log-probs (detached) for the KL term.
        meta: per-turn bookkeeping (tokens, FLOPs, ...).
    """

    context: Context
    action_ids: List[int]
    action_text: str
    depth: int = 1
    old_logprobs: Any = None
    old_logprobs_per_loop: Any = None
    reward: float = 0.0
    info: Dict[str, Any] = field(default_factory=dict)
    prompt_ids: Optional[List[int]] = None
    ref_logprobs: Any = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Episode:
    instance_id: str
    turns: List[TurnSample]
    reward: float = 0.0
    success: bool = False
    group_id: Optional[str] = None
    reward_components: Dict[str, float] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RolloutBatch:
    """Episodes of one update step. ``advantages[j]`` is episode j's (group-normalised) advantage."""

    episodes: List[Episode]
    advantages: Optional[Sequence[float]] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class RewardFn(Protocol):
    def __call__(self, episode: Episode) -> Tuple[float, Dict[str, float]]:
        """Return ``(total_reward, components)``; log each component separately."""
        ...


@runtime_checkable
class LossFn(Protocol):
    """Pluggable policy loss. ``name`` ∈ {"grpo", "rltt", ...}."""

    name: str

    def __call__(self, policy: PolicyEngine, batch: RolloutBatch) -> Tuple[Any, Dict[str, float]]:
        """Return ``(scalar loss tensor with grad, metrics)``."""
        ...


EnvFactory = Callable[[], Environment]


class Trainer(ABC):
    """Model-agnostic RL trainer: a policy engine + env + reward fn + pluggable loss."""

    def __init__(
        self,
        policy: PolicyEngine,
        env_factory: EnvFactory,
        reward_fn: RewardFn,
        loss_fn: LossFn,
        config: Dict[str, Any],
    ) -> None:
        self.policy = policy
        self.env_factory = env_factory
        self.reward_fn = reward_fn
        self.loss_fn = loss_fn
        self.config = config

    @abstractmethod
    def rollout(self, instances: Sequence[Any]) -> List[Episode]:
        """Collect episodes (with old log-probs) for the given instances."""

    @abstractmethod
    def train(self) -> Dict[str, Any]:
        """Run training; return final metrics and the saved checkpoint path."""

    def evaluate(self, instances: Sequence[Any]) -> Dict[str, float]:  # pragma: no cover - optional
        raise NotImplementedError
