#!/usr/bin/env python3
"""RQ2.2 §5 — post-RL evaluation: depth sweep d = 1..4 (gate off) + exit-gate thresholds.

For one checkpoint (``--label`` names it; every label has its OWN results/raw directory, because
RQ1's harness names every Ouro adapter ``ouro_d{depth}`` and would mix checkpoints), runs the
RQ1 harness as subprocesses (study folders never import each other):

* Evaluation A (full episodes): ``run_eval_a.py`` at d ∈ {1,2,3,4} and gate τ ∈ {0.3,0.5,0.7,0.9}
* Evaluation B (per-turn, RQ1's frozen states): ``run_eval_b.py`` at d ∈ {1,2,3,4}

    python experiments/rq2_2_ouro_grpo_rltt/scripts/eval_depths.py \
        --policy rl/rq22_ouro_grpo_sokoban_curriculum_s0 --label grpo_sokoban --env sokoban
    # SFT reference through the same paths (compare with RQ1's curves)
    python .../eval_depths.py --policy ouro_sft --label ouro_sft --env all
    # val sweep for select_best.py's tie-break (Eval A only: Eval B states are test states)
    python .../eval_depths.py --policy <ckpt> --label grpo_sokoban --split val --depths 1 2 4 --skip-gate --skip-b

Outputs: ``results/eval_<split>/<label>/`` (``episode_summary.csv``, ``gate_summary.csv``,
``eval_a_*.json``, ``turn_type_summary.csv``, ``meta.json``) and raw JSONL under
``<outputs>/rq2_2_ouro_grpo_rltt/eval_<split>/<label>/``. Re-running skips finished cells
(``--force`` redoes them). Eval B files are append-only in RQ1's script, so each Eval B cell
gets its own directory and a ``DONE`` marker; a partial one is moved aside, never appended to.

Eval B never rebuilds states: ``eval_b_states.jsonl`` must be RQ1's frozen file (``--states``,
default ``<outputs>/rq1_depth_sweep/eval_b_states.jsonl``). If it is missing Eval B is reported
as missing and the exit code is 3 (Eval A still runs).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.paths import get_paths  # noqa: E402

STUDY = "rq2_2_ouro_grpo_rltt"
RQ1 = ROOT / "experiments/rq1_depth_sweep/scripts"
RESULTS = ROOT / "experiments" / STUDY / "results"
GATES = [0.3, 0.5, 0.7, 0.9]


def label_dirs(label: str, split: str, limit=None):
    """(results dir, raw dir) of one checkpoint label and split; unique per label. Debug runs
    (``--limit``) live in their own ``eval_<split>_limitN`` tree so they never count as results."""
    if not label or "/" in label or label.startswith("."):
        raise ValueError(f"--label must be a plain directory name, got {label!r}")
    tree = f"eval_{split}" + (f"_limit{limit}" if limit else "")
    return RESULTS / tree / label, get_paths().outputs / STUDY / tree / label


def check_label_policy(results: Path, policy: str) -> None:
    """A label is bound to one policy: refuse to mix two checkpoints in one directory."""
    meta = results / "meta.json"
    if meta.exists():
        old = json.loads(meta.read_text()).get("policy")
        if old and old != str(policy):
            raise SystemExit(f"{results} already holds results of {old!r}; use another --label for {policy!r}")


def run(cmd: List[Any], dry: bool) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    if not dry:
        subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def eval_a_cmds(args, results: Path, raw: Path) -> List[List[Any]]:
    common = ["--policy", args.policy, "--env", args.env, "--difficulty", "all", "--split", args.split,
              "--out", raw / "eval_a", "--results-dir", results]
    if args.limit:
        common += ["--limit", args.limit]
    if args.device:
        common += ["--device", args.device]
    if args.force:
        common += ["--force"]
    cells = [(d, 1.0) for d in args.depths]
    if not args.skip_gate:
        cells += [(4, g) for g in args.gates]
    return [[sys.executable, RQ1 / "run_eval_a.py", *common, "--depth", d, "--exit-threshold", t] for d, t in cells]


def run_eval_b_cell(args, results: Path, raw: Path, depth: int, states: Path, env: str) -> None:
    """One Eval B cell = (depth, env); ``DONE`` is written only after the subprocess succeeded."""
    cell = raw / "eval_b" / f"d{depth}_{env}"
    out = results / "eval_b" / f"d{depth}_{env}"
    done = cell / "DONE"
    if done.exists() and not args.force:
        print(f"eval B d={depth} {env}: done, skipped", flush=True)
        return
    for d in (cell, out):  # RQ1's Eval B appends: never append to an old/partial file
        if d.exists() and any(d.iterdir()) and not args.dry_run:
            old = d.with_name(f"{d.name}.old-{dt.datetime.now():%Y%m%d-%H%M%S}")
            d.rename(old)
            print(f"moved {d} -> {old}", flush=True)
    cmd = [sys.executable, RQ1 / "run_eval_b.py", "--policy", args.policy, "--depth", depth, "--env", env,
           "--split", args.split, "--out", cell, "--results-dir", out, "--states", states]
    if args.limit:
        cmd += ["--limit", args.limit]
    if args.device:
        cmd += ["--device", args.device]
    run(cmd, args.dry_run)
    if not args.dry_run:
        cell.mkdir(parents=True, exist_ok=True)
        done.write_text(dt.datetime.now().isoformat(timespec="seconds"))


def merge_turn_summaries(results: Path) -> int:
    """Rebuild ``<label>/turn_type_summary.csv`` from the per-depth Eval B summaries."""
    rows: List[Dict[str, Any]] = []
    for p in sorted(q for q in results.glob("eval_b/d[1-4]_*/turn_type_summary.csv") if ".old-" not in str(q)):
        with open(p, newline="", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    if rows:
        with open(results / "turn_type_summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return len(rows)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="checkpoint dir / load_policy name (e.g. rl/<run_id>, ouro_sft)")
    ap.add_argument("--label", required=True, help="result directory name, unique per checkpoint")
    ap.add_argument("--env", default="all", choices=["sokoban", "nestful", "all"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--gates", type=float, nargs="+", default=GATES)
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--skip-b", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--states", default=None, help="RQ1's frozen eval_b_states.jsonl")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    results, raw = label_dirs(args.label, args.split, args.limit)
    check_label_policy(results, args.policy)
    if not args.dry_run:
        results.mkdir(parents=True, exist_ok=True)
        raw.mkdir(parents=True, exist_ok=True)
        (results / "meta.json").write_text(json.dumps({
            "policy": str(args.policy), "label": args.label, "split": args.split, "env": args.env,
            "limit": args.limit, "updated": dt.datetime.now().isoformat(timespec="seconds")}, indent=2))
    if not args.skip_a:
        for cmd in eval_a_cmds(args, results, raw):
            run(cmd, args.dry_run)
    rc = 0
    if not args.skip_b:
        states = Path(args.states) if args.states else get_paths().outputs / "rq1_depth_sweep" / "eval_b_states.jsonl"
        if not states.exists():
            print(f"MISSING: Eval B states {states} (RQ1's frozen file; get it from Umit and pass --states). "
                  "Not rebuilding it. Eval B skipped.", flush=True)
            rc = 3
        else:
            for env in (("sokoban", "nestful") if args.env == "all" else (args.env,)):
                for d in args.depths:
                    run_eval_b_cell(args, results, raw, d, states, env)
            if not args.dry_run:
                print(f"turn_type_summary.csv: {merge_turn_summaries(results)} rows", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
