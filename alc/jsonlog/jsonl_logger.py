"""Unified structured JSONL logging for Task A evaluations."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional


REQUIRED_FIELDS = (
    "benchmark",
    "sample_id",
    "turn",
    "observation",
    "action",
    "tool_feedback",
    "depth",
    "generated_tokens",
    "latency_s",
    "reward",
    "success",
    "compute",
)


@dataclass
class TurnRecord:
    benchmark: str
    sample_id: str
    turn: int
    observation: Any
    action: Any
    tool_feedback: Any = None
    depth: Optional[int] = None
    generated_tokens: Optional[int] = None
    latency_s: Optional[float] = None
    reward: Optional[float] = None
    success: Optional[bool] = None
    compute: Optional[Dict[str, Any]] = None
    # Extra structured fields (kept separate from required schema)
    prompt_tokens: Optional[int] = None
    metric_family: Optional[str] = None  # e.g. "nestful_official" | "nestful_interactive" | "ragen_sokoban"
    episode_done: Optional[bool] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Ensure required keys always present even if None.
        for k in REQUIRED_FIELDS:
            d.setdefault(k, None)
        return d


class JSONLLogger:
    def __init__(self, path: str):
        self.path = path
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8")

    def log(self, record: TurnRecord) -> None:
        self._fh.write(json.dumps(record.to_dict(), ensure_ascii=False, default=str) + "\n")
        self._fh.flush()

    def log_dict(self, payload: Dict[str, Any]) -> None:
        for k in REQUIRED_FIELDS:
            payload.setdefault(k, None)
        self._fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "JSONLLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
