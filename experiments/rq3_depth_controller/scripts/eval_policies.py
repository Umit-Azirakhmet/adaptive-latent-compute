#!/usr/bin/env python3
"""RQ3: every depth policy through one harness (spec §5-6). Three subcommands.

State level (CPU; RQ1 test states, labels v1 = evaluation only)::

    python .../eval_policies.py state --env sokoban --policies fixed:1 fixed:2 fixed:3 fixed:4 gate:0.3 gate:0.5 \
        gate:0.7 gate:0.9 oracle [uncertainty:<rules.json>] [controller:<ckpt.pt>[:argmax]] [--features test_v1]

Episode level (GPU, greedy backbone, batched)::

    python .../eval_policies.py episodes --env sokoban --split test --policies fixed:4 gate:0.3 ... [--limit N]

Rebuild the episode CSV from finished cells::

    python .../eval_policies.py summarize --split test --env sokoban

Policy specs: ``fixed:d``, ``gate:t``, ``oracle`` (state level: labels; episode level: online checker search),
``uncertainty:<json>`` (one rule or a list, from ``tune_uncertainty.py``), ``controller:<pt>[:argmax|:sample[:β]]``
(supervised or RL; β = prior shift −β·d, ``alc.controller.policy``). Raw rows go to ``<outputs>/rq3_depth_controller/``; summaries
to ``experiments/rq3_depth_controller/results/``. An episode cell (policy, env, difficulty) is skipped when its
DONE marker exists.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.paths import get_paths  # noqa: E402

STUDY = "rq3_depth_controller"
RESULTS = ROOT / "experiments" / STUDY / "results"
V1 = ROOT / "experiments/rq1_depth_sweep/results/oracle_labels_v1.jsonl"
RQ1_TURNS = ROOT / "outputs/rq1_depth_sweep/rq1_turns.jsonl"
SOKOBAN_N_PER_DIFF = 300  # = RQ1 Eval A
DIFFS = {"sokoban": ("easy", "medium", "hard"), "nestful": ("2", "3", "4+")}


def out_root() -> Path:
    return get_paths().outputs / STUDY


# ------------------------------------------------------------------ policy specs
def parse_policies(specs: List[str], *, level: str) -> List[Tuple[str, Dict[str, Any]]]:
    """``[(name, spec)]``; spec has ``kind`` in fixed/gate/oracle/rule."""
    from alc.controller.baselines import FixedDepth, UncertaintyRule

    out: List[Tuple[str, Dict[str, Any]]] = []
    for s in specs:
        kind, _, arg = s.partition(":")
        if kind == "fixed":
            r = FixedDepth(int(arg))
            out.append((r.name, {"kind": "rule", "rule": r}))
        elif kind == "gate":
            t = float(arg)
            if not 0 < t < 1:
                raise ValueError(f"gate threshold must be in (0, 1), got {t}")
            out.append((f"gate_{t:g}", {"kind": "gate", "threshold": t}))
        elif kind == "oracle":
            out.append(("oracle", {"kind": "oracle"}))
        elif kind == "uncertainty":
            obj = json.loads(Path(arg).read_text())
            for d in (obj if isinstance(obj, list) else [obj]):
                r = UncertaintyRule(d["cutpoints"], name=d.get("name"), signal=d.get("signal", "entropy"))
                out.append((r.name, {"kind": "rule", "rule": r}))
        elif kind == "controller":
            from alc.controller.policy import ControllerRule, load_controller

            path, _, rest = arg.partition(":")
            mode, _, beta = rest.partition(":")
            mode = mode or "argmax"
            net, meta = load_controller(Path(path))
            nm = f"{Path(path).stem}_{mode}" + (f"_b{float(beta):g}" if beta else "")  # file stem: unique per checkpoint
            r = ControllerRule(net, mode=mode, name=nm, depth_penalty=float(beta or 0.0), seed=0)
            out.append((r.name, {"kind": "rule", "rule": r}))
        else:
            raise ValueError(f"unknown policy spec {s!r}")
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate policy names {names}")
    return out


# ------------------------------------------------------------------ state level
def cmd_state(a: argparse.Namespace) -> int:
    from alc.controller import harness as H
    from alc.controller.baselines import LabelOracle, load_labels
    from alc.controller.cache import FeatureCache

    labels = {h: r for h, r in load_labels(Path(a.labels)).items() if r["env"] == a.env}
    hashes = sorted(labels, key=lambda h: (labels[h]["instance_id"], labels[h]["turn_idx"], h))
    turns = H.load_rq1_turns(Path(a.turns))
    chk = H.check_labels_vs_turns(labels, turns)
    print("labels vs RQ1 rows:", chk)
    if chk["missing_rows"] or chk["disagreements"]:
        print("labels and RQ1 per-state rows disagree; stopping")
        return 3
    pols = parse_policies(a.policies, level="state")
    cache = None
    if any(s["kind"] == "rule" and getattr(s["rule"], "needs_features", False) for _, s in pols):
        cache = FeatureCache(out_root() / "features" / a.features).load()
    raw = out_root() / "state_level" / a.name
    raw.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for name, s in pols:
        if s["kind"] == "gate":
            rows = H.eval_gate_states(s["threshold"], hashes, labels, turns)
        elif s["kind"] == "oracle":
            rows = H.eval_rule_states(LabelOracle(labels), hashes, labels, turns, policy="oracle")
        else:
            rows = H.eval_rule_states(s["rule"], hashes, labels, turns, cache, policy=name)
        with open(raw / f"{a.env}_{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        for diff in ("all",) + DIFFS[a.env]:
            sub = rows if diff == "all" else [r for r in rows if r["difficulty"] == diff]
            if sub:
                rows_out.append({"policy": name, "env": a.env, "difficulty": diff,
                                 **H.summarize_states(sub, n_boot=a.n_boot if diff == "all" else 0)})
        print(f"{name}: done ({len(rows)} states)")
    out = RESULTS / f"state_level_{a.name}_{a.env}.csv"
    write_csv(out, rows_out)
    print(f"wrote {out}")
    return 0


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})


# ------------------------------------------------------------------ episode level
def instances(env: str, split: str, diff: str, limit: Optional[int]) -> List[Tuple[Any, str]]:
    from alc.splits import nestful_ids, sokoban_seeds

    ids = sokoban_seeds(split, diff)[:SOKOBAN_N_PER_DIFF] if env == "sokoban" else nestful_ids(split, diff)
    return [(i, diff) for i in (ids[:limit] if limit else ids)]


def episode_dir(split: str, limit: Optional[int], tiny: bool = False) -> Path:
    name = f"{split}_limit{limit}" if limit else split
    return out_root() / ("episodes_tiny_smoke" if tiny else "episodes") / name


def cmd_episodes(a: argparse.Namespace) -> int:
    pols = parse_policies(a.policies, level="episode")
    diffs = a.difficulty or list(DIFFS[a.env])
    root = episode_dir(a.split, a.limit, a.tiny)
    todo = [(n, s, d) for n, s in pols for d in diffs if not (root / n / f"{a.env}_{d}.DONE").exists()]
    n_ep = {d: len(instances(a.env, a.split, d, a.limit)) for d in diffs}
    print(f"{len(todo)} cells to run ({sum(n_ep[d] for _, _, d in todo)} episodes) -> {root}")
    for n, _, d in todo:
        print(f"  {n:24s} {a.env}/{d}: {n_ep[d]} episodes")
    if a.dry_run or not todo:
        return 0
    from alc.controller.rollout import collect_controlled_episodes, episode_record
    from alc.models import load_policy
    from alc.rl.rewards import make_reward_fn
    from alc.rl.rollout import EnvPool, make_env_factory

    if a.tiny:  # CPU smoke run: tiny random Ouro, separate output dir, no summary CSV in results/
        from alc.controller.testing import tiny_ouro_engine_real_tok

        eng = tiny_ouro_engine_real_tok(depth=4)
    else:
        eng = load_policy(a.policy_model, device=a.device, depth=4)
    pool = EnvPool(make_env_factory(a.env))
    reward = make_reward_fn(a.env)
    meta = {"reuse_loop1": not a.no_reuse_loop1, "policy_model": a.policy_model, "adapter_path": getattr(eng, "adapter_path", None), "gpu": eng.gpu,
            "split": a.split, "limit": a.limit, "batched": True, "decoding": "greedy"}
    for name, s, d in todo:
        inst = instances(a.env, a.split, d, a.limit)
        t0 = time.time()
        kw = {"rule": s["rule"]} if s["kind"] == "rule" else ({"gate": s["threshold"]} if s["kind"] == "gate"
                                                              else {"oracle": True})
        eps = collect_controlled_episodes(eng, pool, inst, reward_fn=reward, batch_size=a.batch_size,
                                          max_batch_tokens=a.max_batch_tokens, max_turns=a.max_turns,
                                          reuse_loop1=not a.no_reuse_loop1, **kw)
        cell = root / name
        cell.mkdir(parents=True, exist_ok=True)
        with open(cell / f"{a.env}_{d}.jsonl", "w") as f:
            for ep in eps:
                f.write(json.dumps({**episode_record(ep, policy=name), "split": a.split}, default=str) + "\n")
        (cell / "meta.json").write_text(json.dumps(meta, indent=2))
        (cell / f"{a.env}_{d}.DONE").write_text(f"{len(eps)} episodes in {time.time() - t0:.0f}s\n")
        print(f"{name} {a.env}/{d}: {sum(e.success for e in eps)}/{len(eps)} solved, {time.time() - t0:.0f}s", flush=True)
    return summarize(a.split, a.env, a.limit, a.tiny)


def summarize(split: str, env: str, limit: Optional[int] = None, tiny: bool = False) -> int:
    from alc.controller import harness as H

    root = episode_dir(split, limit, tiny)
    rows_out = []
    for cell in sorted(p for p in root.glob("*") if p.is_dir()):
        allrows = []
        for d in DIFFS[env]:
            f = cell / f"{env}_{d}.jsonl"
            if (cell / f"{env}_{d}.DONE").exists():
                rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
                allrows += rows
                rows_out.append({"policy": cell.name, "env": env, "difficulty": d, **H.summarize_episodes(rows)})
        if allrows and len({r["difficulty"] for r in allrows}) == len(DIFFS[env]):
            rows_out.append({"policy": cell.name, "env": env, "difficulty": "all", **H.summarize_episodes(allrows)})
    if not rows_out:
        print(f"no finished cells under {root}")
        return 0
    out = (root / f"summary_{env}.csv") if tiny else RESULTS / f"episodes_{split}{f'_limit{limit}' if limit else ''}_{env}.csv"
    write_csv(out, rows_out)
    print(f"wrote {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("state")
    s.add_argument("--env", required=True, choices=["sokoban", "nestful"])
    s.add_argument("--policies", nargs="+", required=True)
    s.add_argument("--features", default="test_v1")
    s.add_argument("--labels", default=str(V1))
    s.add_argument("--turns", default=str(RQ1_TURNS))
    s.add_argument("--name", default="test_v1")
    s.add_argument("--n-boot", type=int, default=1000)
    e = sub.add_parser("episodes")
    e.add_argument("--env", required=True, choices=["sokoban", "nestful"])
    e.add_argument("--split", default="test", choices=["val", "test"])
    e.add_argument("--policies", nargs="+", required=True)
    e.add_argument("--difficulty", nargs="+", default=None)
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--policy-model", default="ouro_sft")
    e.add_argument("--device", default=None)
    e.add_argument("--batch-size", type=int, default=64)
    e.add_argument("--max-batch-tokens", type=int, default=16384)  # memory only (R13)
    e.add_argument("--max-turns", type=int, default=None, help="cap episode length (smoke runs only)")
    e.add_argument("--tiny", action="store_true", help="CPU smoke run with a tiny random Ouro")
    e.add_argument("--no-reuse-loop1", action="store_true",
                   help="controller rules run a separate loop-1 pass (charged as flops_ctrl) instead of sharing loop 1")
    e.add_argument("--dry-run", action="store_true")
    m = sub.add_parser("summarize")
    m.add_argument("--env", required=True, choices=["sokoban", "nestful"])
    m.add_argument("--split", default="test")
    m.add_argument("--limit", type=int, default=None)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "state":
        return cmd_state(a)
    if a.cmd == "episodes":
        return cmd_episodes(a)
    return summarize(a.split, a.env, a.limit)


if __name__ == "__main__":
    sys.exit(main())
