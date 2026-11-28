"""Loaders for the RQ4 report (CPU only; logged results). Team rows come from eval_team.py; single-agent references on
the same 300 test boards are taken from the RQ3 episode rows (first 100 test seeds per difficulty)."""

from __future__ import annotations

import csv
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from alc.paths import get_paths  # noqa: E402

STUDY = ROOT / "experiments/rq4_multiagent_budget"
RESULTS = STUDY / "results"
REPORT = STUDY / "report/rq4_report"
OUT = get_paths().outputs / "rq4_multiagent_budget"
OUT3 = get_paths().outputs / "rq3_depth_controller"
DIFFS = ("easy", "medium", "hard")
ROLES = ("planner", "executor", "validator", "single")
BACKBONE_NAMES = {"base": "Ouro-1.4B base", "sft": "ouro_sft", "rl": "RL (GRPO) adapter"}


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def read_csv(p: Path) -> List[Dict[str, str]]:
    return list(csv.DictReader(open(p))) if p.exists() else []


def fnum(x: Any) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=None)
def team_rows(condition: str, result_set: str = "test_n100") -> List[Dict[str, Any]]:
    out = []
    for d in DIFFS:
        cell = OUT / "episodes" / result_set / condition
        if not (cell / f"sokoban_{d}.DONE").exists():
            raise FileNotFoundError(f"{result_set}/{condition}/{d} not finished")
        out += read_jsonl(cell / f"sokoban_{d}.jsonl")
    return out


def team_summary(result_set: str = "test_n100") -> Dict[str, Dict[str, Dict[str, Optional[float]]]]:
    out: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    for r in read_csv(RESULTS / f"team_{result_set}_sokoban.csv"):
        out.setdefault(r["condition"], {})[r["difficulty"]] = {k: fnum(v) for k, v in r.items() if k not in ("condition", "difficulty")}
    return out


def probe(kind: str, tag: str) -> List[Dict[str, Optional[float]]]:
    return [{k: fnum(v) for k, v in r.items()} for r in read_csv(RESULTS / f"probe_{kind}_{tag}.csv")]


def probe_rows(kind: str, tag: str) -> List[Dict[str, Any]]:
    return read_jsonl(OUT / "probe" / f"{kind}_{tag}.jsonl")


def subset_ids(n: int = 100) -> List[str]:
    from alc.splits import sokoban_seeds

    return [f"sokoban-{d}-{s}" for d in DIFFS for s in sokoban_seeds("test", d)[:n]]


def rq3_single(policy: str, n: int = 100) -> Dict[str, Any]:
    """RQ3 single-agent episode rows restricted to the RQ4 test subset (no budget cap)."""
    keep = set(subset_ids(n))
    rows = []
    for d in DIFFS:
        rows += [r for r in read_jsonl(OUT3 / "episodes" / "test" / policy / f"sokoban_{d}.jsonl") if r["instance_id"] in keep]
    if len(rows) != len(keep):
        raise ValueError(f"{policy}: {len(rows)} rows on the {len(keep)}-board subset")
    return {"rows": rows, "success": sum(r["solved"] for r in rows) / len(rows),
            "C_compute": sum(r["C_compute"] for r in rows) / len(rows),
            "flops_T": sum(r["flops_total"] for r in rows) / len(rows) / 1e12}


def replay(seed: int, difficulty: str, actions: Sequence[str]) -> Dict[str, Any]:
    import numpy as np

    from alc.sokoban.env import SokobanTask

    t = SokobanTask(strict_seeds=False)
    t.reset(int(seed), difficulty)
    states, infos = [t.state], []
    fixed = t.env.room_fixed.copy()
    targets = {(int(r), int(c)) for r, c in zip(*np.where(fixed == 2))}
    for a in actions:
        _, _, done, info = t.step(a)
        infos.append(info)
        states.append(t.state)
        if done:
            break
    return {"fixed": fixed, "targets": targets, "states": states, "infos": infos, "success": bool(t.success),
            "optimal_len": t.optimal_len}
