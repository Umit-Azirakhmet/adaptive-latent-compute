#!/usr/bin/env python3
"""RQ4 team evaluation (Sokoban): measure the budget B, run conditions on boards, summarise.

    python .../eval_team.py budget [--per-diff 32]                       # B = median cost of P2/E2/V2 on val tune boards
    python .../eval_team.py episodes --split test --per-diff 100 --conditions team:P2E2V2 team:P3E1V3 team:P4E1V2 \
        single:ctrl:<pt> team:ctrl:<pt> noval:ctrl:<pt>
    python .../eval_team.py summarize --split test --per-diff 100

Condition specs: ``team:P{d}E{d}V{d}`` (fixed role depths), ``noval:P{d}E{d}`` (no validator), ``single:d{d}`` (single
agent, fixed depth), ``{team,noval,single}:ctrl:<controller.pt>`` (learned, argmax). Optional ``@P=base,E=rl,V=base``: backbone
per role (base / sft / rl); unlisted roles use ``--policy`` (default ouro_sft). Every condition uses the same budget
B (``results/budget.json``; ``--budget none`` disables it). Rows: ``<outputs>/rq4_multiagent_budget/episodes/...``
(DONE markers, resumable); summary: ``results/team_<split>_n<per_diff>_sokoban.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/rq3_depth_controller/scripts"))

RESULTS = ROOT / "experiments/rq4_multiagent_budget/results"
DIFFS = ("easy", "medium", "hard")
ROLE_KEYS = {"P": "planner", "E": "executor", "V": "validator"}
# backbone aliases for the role-backbone ablation (DECISIONS M5)
BACKBONES = {"base": "ouro_base", "sft": "ouro_sft", "rl": "rl/rq22_ouro_grpo_sokoban_curriculum_s0"}


def out_root() -> Path:
    from alc.paths import get_paths

    return get_paths().outputs / "rq4_multiagent_budget"


def instances(split: str, diff: str, n: int) -> List[Tuple[int, str]]:
    from build_val_labels import val_role

    from alc.splits import sokoban_seeds

    ids = sokoban_seeds(split, diff)
    if split == "val":
        ids = [s for s in ids if val_role(f"sokoban-{diff}-{s}") == "tune"]
    return [(s, diff) for s in ids[:n]]


def parse_backbones(suffix: str) -> Dict[str, str]:
    """``P=base,E=rl,V=base`` -> {role: backbone alias}; ``E`` maps to the single agent's role too."""
    out: Dict[str, str] = {}
    for part in filter(None, suffix.split(",")):
        k, _, v = part.partition("=")
        if k not in ROLE_KEYS or v not in BACKBONES:
            raise ValueError(f"bad backbone assignment {part!r} (roles P/E/V, backbones {sorted(BACKBONES)})")
        out[ROLE_KEYS[k]] = v
    return out


def parse_condition(spec: str):
    """-> (name, TeamConfig kwargs (without budget), policy factory, {role: backbone alias})."""
    spec, _, bsuffix = spec.partition("@")
    backbones = parse_backbones(bsuffix)
    if "executor" in backbones:
        backbones["single"] = backbones["executor"]
    tag = "".join(f"_{k}{backbones[r]}" for k, r in ROLE_KEYS.items() if r in backbones)
    name, cfg, pol = _parse_condition(spec)
    return name + tag, cfg, pol, backbones


def _parse_condition(spec: str):
    from alc.controller.policy import ControllerRule, load_controller
    from alc.multiagent.team import FixedRoleDepths

    kind, _, rest = spec.partition(":")
    if kind not in ("team", "noval", "single"):
        raise ValueError(f"bad condition {spec!r}")
    cfg = {"team": {}, "noval": {"validator": False}, "single": {"planner": False, "validator": False, "executor_role": "single"}}[kind]
    if rest.startswith("ctrl:"):
        path = Path(rest[5:])
        net, _ = load_controller(path)
        name = f"{kind}_ctrl_{path.stem}"
        return name, cfg, (lambda: ControllerRule(net, "argmax", name=name))
    if kind == "single":
        m = re.fullmatch(r"d([1-4])", rest)
        if not m:
            raise ValueError(spec)
        return f"single_d{m.group(1)}", cfg, (lambda: FixedRoleDepths({"single": int(m.group(1))}))
    m = re.fullmatch(r"((?:[PEV][1-4])+)", rest)
    if not m:
        raise ValueError(spec)
    depths = {ROLE_KEYS[k]: int(v) for k, v in re.findall(r"([PEV])([1-4])", rest)}
    if kind == "team" and set(depths) != {"planner", "executor", "validator"}:
        raise ValueError(f"team condition needs P, E and V depths: {spec}")
    if kind == "noval" and set(depths) != {"planner", "executor"}:
        raise ValueError(f"no-validator condition needs P and E depths: {spec}")
    return f"{kind}_{rest}", cfg, (lambda: FixedRoleDepths(depths))


def load_budget(arg: Optional[str]) -> Optional[float]:
    if arg == "none":
        return None
    if arg:
        return float(arg)
    p = RESULTS / "budget.json"
    if not p.exists():
        raise SystemExit(f"no {p}: run the 'budget' subcommand first (or pass --budget)")
    return float(json.loads(p.read_text())["B"])


_ENGINES: Dict[str, Any] = {}


def engine_for(alias_or_policy: str, device: Optional[str] = None):
    """Load each backbone once per process (base / sft / rl alias or a policy name)."""
    key = BACKBONES.get(alias_or_policy, alias_or_policy)
    if key not in _ENGINES:
        from alc.models import load_policy

        _ENGINES[key] = load_policy(key, device=device, depth=4)
    return _ENGINES[key]


def run_cells(eng, spec: str, split: str, per_diff: int, budget: Optional[float], root: Path, *, batch_size: int,
              max_batch_tokens: int, log=print, device: Optional[str] = None) -> str:
    from alc.multiagent.team import TeamConfig, TeamRunner, team_record
    from alc.rl.rollout import EnvPool, make_env_factory

    name, cfgkw, pol, backbones = parse_condition(spec)
    engines = {role: engine_for(alias, device) for role, alias in backbones.items()}
    cell = root / name
    cell.mkdir(parents=True, exist_ok=True)
    pool = EnvPool(make_env_factory("sokoban"))
    for d in DIFFS:
        if (cell / f"sokoban_{d}.DONE").exists():
            continue
        t0 = time.time()
        runner = TeamRunner(eng, pol(), TeamConfig(budget=budget, **cfgkw), batch_size=batch_size, max_batch_tokens=max_batch_tokens,
                            engines=engines)
        eps = runner.run(pool, instances(split, d, per_diff))
        with open(cell / f"sokoban_{d}.jsonl", "w") as f:
            for ep in eps:
                f.write(json.dumps(team_record(ep, policy=name), default=str) + "\n")
        (cell / f"sokoban_{d}.DONE").write_text(f"{len(eps)} episodes in {time.time() - t0:.0f}s\n")
        log(f"{name} {d}: {sum(e.success for e in eps)}/{len(eps)} solved, {time.time() - t0:.0f}s", flush=True)
    (cell / "meta.json").write_text(json.dumps({"spec": spec, "budget": budget, "split": split, "per_diff": per_diff,
                                                "backbones": {r: BACKBONES[a] for r, a in backbones.items()}}, indent=2))
    return name


# ------------------------------------------------------------------ summary
def summarize_rows(rows: List[Dict[str, Any]], n_boot: int = 1000) -> Dict[str, Any]:
    import numpy as np

    n = len(rows)
    s = np.array([r["solved"] for r in rows], float)
    rng = np.random.default_rng(0)
    bs = [s[rng.integers(0, n, n)].mean() for _ in range(n_boot)] if n else [0]
    out: Dict[str, Any] = {"n": n, "success": float(s.mean()) if n else None, "success_lo": float(np.quantile(bs, .025)),
                           "success_hi": float(np.quantile(bs, .975)),
                           "C_compute": statistics.mean(r["C_compute"] for r in rows),
                           "flops_total_T": statistics.mean(r["flops_total"] for r in rows) / 1e12,
                           "moves": statistics.mean(r["moves"] for r in rows)}
    cost: Dict[str, float] = {}
    for role in ("planner", "executor", "validator", "single"):
        ts = [t for r in rows for t in r["role_turns"] if t["role"] == role]
        if ts:
            out[f"depth_{role}"] = statistics.mean(t["depth"] for t in ts)
            out[f"turns_{role}"] = len(ts) / n
            cost[role] = sum(t["depth"] * t["n"] for t in ts)
    tot = sum(cost.values()) or 1
    for role, c in cost.items():
        out[f"share_{role}"] = c / tot
    if "depth_executor" in out:
        for role in ("planner", "validator"):
            if f"depth_{role}" in out:
                out[f"ratio_{role[0].upper()}E"] = out[f"depth_{role}"] / out["depth_executor"]
    V = [v for r in rows for v in (r["validator"] or [])]
    if V:
        bad = [v for v in V if not v["correct"]]
        rej = [v for v in V if v["verdict"] == "REJECT"]
        dead = [v for v in V if v["deadlock"]]
        out.update(val_n=len(V), val_reject_rate=len(rej) / len(V),
                   val_precision=(sum(not v["correct"] for v in rej) / len(rej)) if rej else None,
                   val_recall=(sum(v["verdict"] == "REJECT" for v in bad) / len(bad)) if bad else None,
                   val_deadlock_recall=(sum(v["verdict"] == "REJECT" for v in dead) / len(dead)) if dead else None,
                   val_approve_good=(sum(v["verdict"] == "APPROVE" for v in V if v["correct"]) / max(1, sum(v["correct"] for v in V))),
                   val_tp=sum(1 for v in rej if not v["correct"]), val_fp=sum(1 for v in rej if v["correct"]),
                   val_fn=sum(1 for v in bad if v["verdict"] == "APPROVE"),
                   val_tn=sum(1 for v in V if v["correct"] and v["verdict"] == "APPROVE"))
        retry = [v for v in V if v["attempt"] > 0]
        out.update(retry_rate=sum(r["retries"] for r in rows) / max(1, sum(r["moves"] for r in rows)),
                   retry_correct=(sum(v["correct"] for v in retry) / len(retry)) if retry else None)
    P = [p for r in rows for p in (r["plans"] or [])]
    if P:
        out.update(plan_parse=sum(p["len"] > 0 for p in P) / len(P), plan_first_ok=sum(p["first_ok"] for p in P) / len(P),
                   plans_per_ep=len(P) / n)
    if rows[0].get("budget"):
        ex = [r for r in rows if r["budget_exhausted_at"] is not None]
        out.update(budget=rows[0]["budget"], exhausted_rate=len(ex) / n,
                   exhausted_turn=statistics.mean(r["budget_exhausted_at"] for r in ex) if ex else None)
    return out


def set_name(split: str, per_diff: int, tag: Optional[str] = None) -> str:
    return f"{split}_n{per_diff}" + (f"_{tag}" if tag else "")


def summarize(split: str, per_diff: int, tag: Optional[str] = None) -> Path:
    root = out_root() / "episodes" / set_name(split, per_diff, tag)
    rows_out = []
    for cell in sorted(p for p in root.glob("*") if p.is_dir()):
        allrows = []
        for d in DIFFS:
            f = cell / f"sokoban_{d}.jsonl"
            if (cell / f"sokoban_{d}.DONE").exists():
                rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
                allrows += rows
                rows_out.append({"condition": cell.name, "difficulty": d, **summarize_rows(rows)})
        if allrows and len({r["difficulty"] for r in allrows}) == 3:
            rows_out.append({"condition": cell.name, "difficulty": "all", **summarize_rows(allrows)})
    out = RESULTS / f"team_{set_name(split, per_diff, tag)}_sokoban.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for r in rows_out:
        keys += [k for k in r if k not in keys]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows_out:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})
    print(f"wrote {out} ({len(rows_out)} rows)")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("budget")
    b.add_argument("--per-diff", type=int, default=32)
    e = sub.add_parser("episodes")
    e.add_argument("--split", default="test", choices=["val", "test"])
    e.add_argument("--per-diff", type=int, default=100)
    e.add_argument("--conditions", nargs="+", required=True)
    e.add_argument("--budget", default=None, help="number, 'none', or default results/budget.json")
    m = sub.add_parser("summarize")
    m.add_argument("--split", default="test")
    m.add_argument("--per-diff", type=int, default=100)
    for p in (e, m):
        p.add_argument("--tag", default=None, help="separate result set (e.g. 'ablation'): own episode dir and summary CSV")
    for p in (b, e):
        p.add_argument("--policy", default="ouro_sft")
        p.add_argument("--device", default=None)
        p.add_argument("--batch-size", type=int, default=64)
        p.add_argument("--max-batch-tokens", type=int, default=16384)
        p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "summarize":
        summarize(a.split, a.per_diff, a.tag)
        return 0
    if a.cmd == "episodes":
        budget = load_budget(a.budget)
        names = [parse_condition(c)[0] for c in a.conditions]
        if len(set(names)) != len(names):
            raise SystemExit(f"duplicate condition names {names}")
        print(f"{len(a.conditions)} conditions x 3 x {a.per_diff} boards ({a.split}), budget {budget}: {names}")
    else:
        print(f"budget: P2/E2/V2 without cap on {3 * a.per_diff} val tune boards")
    if a.dry_run:
        return 0
    eng = engine_for(a.policy, a.device)
    if a.cmd == "budget":
        from alc.multiagent.team import FixedRoleDepths, TeamConfig, TeamRunner, team_record
        from alc.rl.rollout import EnvPool, make_env_factory

        pool = EnvPool(make_env_factory("sokoban"))
        eps = []
        for d in DIFFS:
            eps += TeamRunner(eng, FixedRoleDepths({"planner": 2, "executor": 2, "validator": 2}), TeamConfig(budget=None),
                              batch_size=a.batch_size, max_batch_tokens=a.max_batch_tokens).run(pool, instances("val", d, a.per_diff))
        costs = [sum(t.depth * t.meta["generated_tokens"] for t in ep.turns) for ep in eps]
        B = float(statistics.median(costs))
        od = out_root() / "budget"
        od.mkdir(parents=True, exist_ok=True)
        with open(od / "budget_episodes.jsonl", "w") as f:
            for ep in eps:
                f.write(json.dumps(team_record(ep, policy="budget_P2E2V2"), default=str) + "\n")
        RESULTS.mkdir(parents=True, exist_ok=True)
        info = {"B": B, "n_episodes": len(eps), "cost_quantiles": [float(x) for x in statistics.quantiles(costs, n=4)],
                "success": sum(e.success for e in eps) / len(eps), "condition": "P2/E2/V2, no cap, val tune boards"}
        (RESULTS / "budget.json").write_text(json.dumps(info, indent=2) + "\n")
        print(json.dumps(info))
        return 0
    root = out_root() / "episodes" / set_name(a.split, a.per_diff, a.tag)
    for spec in a.conditions:
        run_cells(eng, spec, a.split, a.per_diff, budget, root, batch_size=a.batch_size, max_batch_tokens=a.max_batch_tokens,
                  device=a.device)
    summarize(a.split, a.per_diff, a.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
