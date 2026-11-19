"""Unified structured JSONL logging (schema: 01_common_setup §9).

* :class:`TurnRecord` — one per model turn. Task A fields are kept; Stage 0 adds run/study
  metadata, ``gpu``, ``turn_type``, checker ``correct``, ``C_compute_turn``,
  ``flops_estimate`` and ``valid_format``.
* :class:`EpisodeRecord` — one per episode (build with :func:`episode_record_from_turns`).

Raw JSONL goes to ``outputs/<study>/``; summaries to ``experiments/<study>/results/``.
Run ids follow ``rq{n}_{model}_{method}_{env}_{difficulty}_s{seed}`` (master plan §2).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union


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


def _json_default(o: Any) -> Any:
    """Fallback for values ``json`` cannot encode (bytes, numpy, sets, …)."""
    if isinstance(o, (bytes, bytearray)):
        return bytes(o).decode("utf-8", errors="backslashreplace")
    if hasattr(o, "tolist"):
        try:
            return o.tolist()
        except Exception:
            pass
    if isinstance(o, (set, frozenset)):
        return sorted(o, key=repr)
    return str(o)


def sanitize_for_json(obj: Any) -> Any:
    """Make a structure ``json.dumps``-safe.

    NESTful tool outputs can contain dicts whose keys are tuples (or other non-JSON
    types). ``json.dumps(..., default=…)`` only rewrites *values*, so those keys
    raise ``TypeError``. We stringify non-JSON-safe keys; values go through
    :func:`_json_default` via ``json.dumps`` when writing.
    """
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(k, (str, int, float, bool)) or k is None:
                key: Any = k
            else:
                key = str(k)
            out[key] = sanitize_for_json(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(x) for x in obj]
    return obj


def dumps_record(obj: Any) -> str:
    """Serialize a turn/episode dict for JSONL (safe keys + value fallbacks)."""
    return json.dumps(sanitize_for_json(obj), ensure_ascii=False, default=_json_default)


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
    # ---- Stage 0 fields (01_common_setup §9) ----
    run_id: Optional[str] = None
    study: Optional[str] = None            # common_setup | rq1_depth_sweep | ...
    model: Optional[str] = None            # ouro_base | ouro_sft | qwen_sft | ...
    method: Optional[str] = None           # base | sft | grpo | rltt | controller | ...
    depth_policy: Optional[str] = None     # fixed | gate | controller | oracle
    gpu: Optional[str] = None              # e.g. "NVIDIA A100 80GB PCIe"
    split: Optional[str] = None            # train | val | test
    difficulty: Optional[str] = None       # easy|medium|hard (Sokoban) or 2|3|4+ (NESTful)
    seed: Optional[int] = None
    role: Optional[str] = "single"         # single | planner | executor | validator
    turn_type: Optional[str] = None        # planning | dependency | routine | recovery
    correct: Optional[bool] = None         # per-turn checker verdict (strict)
    C_compute_turn: Optional[float] = None # d_t / d_max (None for dense models)
    flops_estimate: Optional[float] = None
    valid_format: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Ensure required keys always present even if None.
        for k in REQUIRED_FIELDS:
            d.setdefault(k, None)
        return d


DEPTH_POLICIES = ("fixed", "gate", "controller", "oracle")
ROLES = ("single", "planner", "executor", "validator")


@dataclass
class EpisodeRecord:
    """One per episode (01_common_setup §9)."""

    run_id: Optional[str]
    sample_id: str
    solved: bool
    turns: int
    invalid_turns: int
    tokens_gen: int
    tokens_prefill: int
    depths_per_turn: List[float]
    C_compute: Optional[float]
    flops_estimate: float
    latency_s: float
    gpu: Optional[str]
    # useful context (optional)
    benchmark: Optional[str] = None
    model: Optional[str] = None
    split: Optional[str] = None
    difficulty: Optional[str] = None
    seed: Optional[int] = None
    depth_policy: Optional[str] = None
    record_type: str = "episode"
    meta: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def episode_record_from_turns(
    turns: Sequence[Union[TurnRecord, Dict[str, Any]]],
    *,
    solved: bool,
    d_max: Optional[int] = 4,
    **extra: Any,
) -> EpisodeRecord:
    """Aggregate turn records. ``d_max=None`` (dense models) leaves ``C_compute`` = None.

    C_compute = Σ d_t·n_t / (d_max·Σ n_t) (01_common_setup §8a).
    """
    rows = [t.to_dict() if isinstance(t, TurnRecord) else dict(t) for t in turns]
    if not rows:
        raise ValueError("episode has no turns")
    gen = [int(r.get("generated_tokens") or 0) for r in rows]
    pre = [int(r.get("prompt_tokens") or 0) for r in rows]
    depths = [float(((r.get("compute") or {}).get("depth")) or r.get("depth") or 1) for r in rows]
    flops = sum(float(r.get("flops_estimate") or (r.get("compute") or {}).get("flops_estimate") or 0.0) for r in rows)
    c = None
    if d_max and sum(gen) > 0:
        c = sum(d * n for d, n in zip(depths, gen)) / (d_max * sum(gen))
    first = rows[0]
    fields_ = dict(
        run_id=first.get("run_id"),
        sample_id=str(first.get("sample_id")),
        solved=bool(solved),
        turns=len(rows),
        invalid_turns=sum(1 for r in rows if r.get("valid_format") is False),
        tokens_gen=sum(gen),
        tokens_prefill=sum(pre),
        depths_per_turn=depths,
        C_compute=c,
        flops_estimate=flops,
        latency_s=sum(float(r.get("latency_s") or 0.0) for r in rows),
        gpu=first.get("gpu"),
        benchmark=first.get("benchmark"),
        model=first.get("model"),
        split=first.get("split"),
        difficulty=first.get("difficulty"),
        seed=first.get("seed"),
        depth_policy=first.get("depth_policy"),
    )
    fields_.update(extra)
    return EpisodeRecord(**fields_)


class JSONLLogger:
    def __init__(self, path: str):
        self.path = path
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8")

    def log(self, record: Union[TurnRecord, "EpisodeRecord"]) -> None:
        self._fh.write(dumps_record(record.to_dict()) + "\n")
        self._fh.flush()

    def log_dict(self, payload: Dict[str, Any]) -> None:
        for k in REQUIRED_FIELDS:
            payload.setdefault(k, None)
        self._fh.write(dumps_record(payload) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "JSONLLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
