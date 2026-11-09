"""Documented interfaces for later RL / adaptive-depth controllers (not implemented)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence


@dataclass
class Trajectory:
    """Multi-turn interaction trajectory for RL updates."""

    sample_id: str
    turns: List[Dict[str, Any]]
    return_g: float
    success: bool
    depths: List[int]


@dataclass
class DepthAction:
    """Discrete compute allocation action for adaptive latent depth."""

    depth: int  # in {1,2,3,4} for Ouro fixed-depth family


class DepthController(Protocol):
    """Chooses recurrent depth given current observation / belief."""

    def select_depth(self, observation: Any, history: Sequence[Dict[str, Any]]) -> DepthAction:
        ...


class RolloutCollector(ABC):
    """Collects trajectories for StarPO / PPO-style updates (future)."""

    @abstractmethod
    def collect(self, n_episodes: int) -> List[Trajectory]:
        raise NotImplementedError("RL rollout collection is out of scope for Task A.")


class PolicyUpdater(ABC):
    """Applies RL updates to planner / depth controller parameters (future)."""

    @abstractmethod
    def update(self, trajectories: List[Trajectory]) -> Dict[str, float]:
        raise NotImplementedError("RL policy updates are out of scope for Task A.")
