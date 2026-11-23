"""Shared helpers for the RQ2.2 figures/tables (standard library only: pandas is not in the env).

Rows are dicts read from ``results/*.csv``; :func:`read_csv` turns numeric cells into floats and
empty cells into ``None``.
"""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

Z95 = 1.959964
Row = Dict[str, Any]


def _num(x: str) -> Any:
    if x == "":
        return None
    try:
        return float(x)
    except ValueError:
        return x


def read_csv(path: Path) -> List[Row]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def group(rows: Iterable[Row], *keys: str) -> Dict[Tuple, List[Row]]:
    out: Dict[Tuple, List[Row]] = defaultdict(list)
    for r in rows:
        out[tuple(r.get(k) for k in keys)].append(r)
    return dict(sorted(out.items(), key=lambda kv: tuple(map(str, kv[0]))))


def model_of(label: str, env: str) -> Optional[str]:
    """eval_depths label → model name (seed-0 main runs evaluated on their own env)."""
    if label == "ouro_sft":
        return "Ouro SFT"
    return {f"grpo_{env}": "Ouro GRPO", f"rltt_{env}": "Ouro RLTT"}.get(label)


def wilson(p: float, n: float) -> Tuple[float, float]:
    d = 1 + Z95 ** 2 / n
    c = (p + Z95 ** 2 / (2 * n)) / d
    h = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / d
    return c - h, c + h


def pool(rows: List[Row]) -> Row:
    """Pool Eval A cells over difficulties (weighted by episodes; Wilson 95% CI)."""
    n = sum(r["n_episodes"] for r in rows)
    p = sum(r["success_rate"] * r["n_episodes"] for r in rows) / n
    lo, hi = wilson(p, n)
    out: Row = {"success": p, "lo": lo, "hi": hi, "n": int(n)}
    if all(r.get("mean_flops") is not None for r in rows):
        out["mean_flops"] = sum(r["mean_flops"] * r["n_episodes"] for r in rows) / n
    return out


def complete(rows: List[Row]) -> bool:
    """Exactly one row for each of the three difficulties."""
    return len(rows) == 3 and len({r["difficulty"] for r in rows}) == 3


def interactive_cells(rows: List[Row]) -> List[Row]:
    """Unconstrained interactive test cells (no official, constrained or aggregate rows)."""
    return [r for r in rows if r.get("env") in ("sokoban", "nestful") and r.get("split") == "test"
            and r.get("difficulty") != "all" and "constrained" not in str(r["condition"])]


def pooled_by_depth(dep: List[Row], rq1: List[Row]) -> List[Row]:
    """(model, env, depth, success, lo, hi, n, mean_flops, source). Incomplete cell sets are left out.
    Ouro SFT comes from our own ``ouro_sft`` label, else from RQ1's committed sweep."""
    src = [{**r, "model": model_of(r["label"], r["env"]), "source": "rq2_2"} for r in interactive_cells(dep)]
    src += [{**r, "model": "Ouro SFT", "source": "rq1"} for r in interactive_cells(rq1)]
    src = [r for r in src if r["model"] and re.fullmatch(r"ouro_d[1-4]", str(r["condition"]))]
    out = []
    for (m, env, cond), g in group(src, "model", "env", "condition").items():
        for source in ("rq2_2", "rq1"):
            s = [r for r in g if r["source"] == source]
            if complete(s):
                out.append({"model": m, "env": env, "depth": int(cond[-1]), "source": source, **pool(s)})
                break
    return out
