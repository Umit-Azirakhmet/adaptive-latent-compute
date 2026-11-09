"""Documented interfaces for future planner/executor integration (Task B+).

These are intentionally unimplemented stubs so later RL / adaptive-depth work
can plug in without reshaping Task A infrastructure.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol


@dataclass
class PlannerDecision:
    """High-level plan for the next agent step."""

    intent: str
    tool_or_action_sketch: Optional[str] = None
    requested_depth: Optional[int] = None
    meta: Optional[Dict[str, Any]] = None


@dataclass
class ExecutorResult:
    """Outcome of executing one planned action / tool call."""

    observation: Any
    reward: float
    done: bool
    info: Dict[str, Any]


class Planner(Protocol):
    def plan(self, observation: Any, history: List[Dict[str, Any]]) -> PlannerDecision:
        ...


class Executor(Protocol):
    def execute(self, decision: PlannerDecision, observation: Any) -> ExecutorResult:
        ...


class PlannerExecutorLoop(ABC):
    """Future multi-turn loop that separates planning from execution."""

    @abstractmethod
    def run_episode(self, initial_observation: Any) -> Dict[str, Any]:
        raise NotImplementedError(
            "Planner/executor loop is reserved for later tasks; Task A only ships interfaces."
        )
