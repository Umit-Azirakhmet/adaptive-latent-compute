"""Gold-sequence replay and the executable subset of NESTful (01_common_setup §3.2).

An instance is **executable** when (a) every gold call's tool has exactly one output
parameter (the only kind the upstream executor supports), (b) the whole gold sequence
executes without error or timeout, and (c) the executed final value matches the gold
answer under ``answers_match`` — otherwise even the expert cannot win the interactive
protocol. Counts per filter stage are reported in ``eval_splits.json``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from alc.nestful.executor import execute_one_call
from alc.nestful.interactive import answers_match
from alc.nestful.official_eval import NestfulSample


def difficulty_bucket(n_calls: int) -> str:
    """Gold-sequence length bucket: '2', '3' or '4+' (length 1 maps to '2'; none exist)."""
    if n_calls <= 2:
        return "2"
    if n_calls == 3:
        return "3"
    return "4+"


def max_turns_for(n_calls: int) -> int:
    """§3.2: gold length + 3 (the final answer turn is one of the extra turns)."""
    return n_calls + 3


@dataclass
class GoldReplay:
    sample_id: str
    ok: bool
    reason: str
    results: List[Any] = field(default_factory=list)
    variable_maps: List[Dict[str, Dict[str, Any]]] = field(default_factory=list)  # map *before* each call
    final_value: Any = None


def single_output(sample: NestfulSample) -> bool:
    specs = {t["name"]: t for t in sample.tools}
    return all(len((specs.get(c["name"]) or {}).get("output_parameters") or {}) == 1 for c in sample.gold_output)


def replay_gold(sample: NestfulSample, timeout_s: int = 10) -> GoldReplay:
    if not sample.gold_output:
        return GoldReplay(sample.sample_id, False, "empty_gold")
    if not single_output(sample):
        return GoldReplay(sample.sample_id, False, "multi_output_tool")
    vm: Dict[str, Dict[str, Any]] = {}
    results, maps = [], []
    for call in sample.gold_output:
        maps.append(dict(vm))
        res, vm, err = execute_one_call(call, sample.tools, vm, timeout_s=timeout_s)
        if err is not None:
            return GoldReplay(sample.sample_id, False, "exec_error" if "Time limit" not in err else "timeout",
                              results, maps)
        results.append(res)
    final = results[-1]
    if not answers_match(final, sample.gold_answer):
        return GoldReplay(sample.sample_id, False, "final_mismatch", results, maps, final)
    return GoldReplay(sample.sample_id, True, "ok", results, maps, final)


def replay_all(samples: Sequence[NestfulSample], workers: int = 16, timeout_s: int = 10) -> List[GoldReplay]:
    """Replay every sample in parallel threads (the sandbox is thread-safe)."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda s: replay_gold(s, timeout_s=timeout_s), samples))
