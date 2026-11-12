"""Frozen G0 interfaces shared by all studies (master plan §4).

* :mod:`alc.interfaces.policy`  — PolicyEngine, Context, GenerationConfig, InferenceResult, LogProbResult
* :mod:`alc.interfaces.env`     — Environment (reset/step/context), info keys, turn types
* :mod:`alc.interfaces.checker` — Checker, ReferenceStep, PerturbedState
* :mod:`alc.interfaces.trainer` — Trainer, LossFn (pluggable), RewardFn, Episode, RolloutBatch
* :mod:`alc.interfaces.logging` — RecordSink; TurnRecord / EpisodeRecord in :mod:`alc.jsonlog`
* :mod:`alc.interfaces.rl`, :mod:`alc.interfaces.planner_executor` — RQ3/RQ4 stubs (Task A)
"""

from alc.interfaces.checker import Checker, PerturbedState, ReferenceStep
from alc.interfaces.env import REQUIRED_INFO_KEYS, TURN_TYPES, Environment, check_info
from alc.interfaces.policy import (
    Context,
    GenerationConfig,
    InferenceResult,
    LogProbResult,
    PolicyEngine,
    as_context,
    merge_gen_config,
)
from alc.interfaces.trainer import Episode, LossFn, RewardFn, RolloutBatch, Trainer, TurnSample

__all__ = [
    "Checker", "PerturbedState", "ReferenceStep",
    "REQUIRED_INFO_KEYS", "TURN_TYPES", "Environment", "check_info",
    "Context", "GenerationConfig", "InferenceResult", "LogProbResult", "PolicyEngine",
    "as_context", "merge_gen_config",
    "Episode", "LossFn", "RewardFn", "RolloutBatch", "Trainer", "TurnSample",
]
