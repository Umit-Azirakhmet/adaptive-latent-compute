"""Pluggable RL losses. ``get_loss("grpo", **kw)``; RQ2.2 registers ``"rltt"`` in ``rltt.py``."""

from __future__ import annotations

from typing import Any, Callable, Dict

from alc.rl.losses.grpo import GRPOLoss

LOSSES: Dict[str, Callable[..., Any]] = {"grpo": GRPOLoss}


def register_loss(name: str, factory: Callable[..., Any]) -> None:
    LOSSES[name] = factory


def get_loss(name: str, **kwargs: Any) -> Any:
    if name not in LOSSES:
        try:  # RLTT lives in alc/rl/losses/rltt.py (RQ2.2) and registers itself on import
            __import__(f"alc.rl.losses.{name}")
        except ImportError:
            pass
    if name not in LOSSES:
        raise KeyError(f"unknown loss {name!r}; known: {sorted(LOSSES)}")
    return LOSSES[name](**kwargs)


__all__ = ["GRPOLoss", "LOSSES", "get_loss", "register_loss"]
