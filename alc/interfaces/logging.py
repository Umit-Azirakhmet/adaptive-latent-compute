"""Logging interface (master plan §4; schema in 01_common_setup §9).

Records are plain dataclasses written one JSON object per line. Studies write raw
JSONL to ``outputs/<study>/`` and small summaries to ``experiments/<study>/results/``.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from alc.jsonlog.jsonl_logger import (  # noqa: F401  (re-export)
    DEPTH_POLICIES,
    ROLES,
    EpisodeRecord,
    JSONLLogger,
    TurnRecord,
    episode_record_from_turns,
)


@runtime_checkable
class RecordSink(Protocol):
    def log(self, record: Any) -> None:
        """Write a ``TurnRecord`` / ``EpisodeRecord`` (any object with ``to_dict``)."""
        ...

    def close(self) -> None:
        ...
