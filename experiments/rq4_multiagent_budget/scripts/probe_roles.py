#!/usr/bin/env python3
"""RQ4 feasibility probe (no training): can few-shot roles work on this backbone? Val states only.

    python experiments/rq4_multiagent_budget/scripts/probe_roles.py [--per-diff 100] [--depths 1 2 3 4] [--dry-run]

* Validator: for each state, a GOOD move (on a shortest path) and a BAD move (a deadlocking move if one exists, else a
  legal non-optimal move, else a wall bump), each judged at d = 1..4 by forced choice (APPROVE vs REJECT).
* Planner: its plan at d = 1..4: parse rate, length, first move optimal, optimal-prefix length.
Reference: the single-move accuracy of the same states at each depth (val labels).
Writes ``results/probe_validator_<tag>.csv``, ``results/probe_planner_<tag>.csv`` (tag: base / sft / rl) and raw rows to ``<outputs>/rq4_multiagent_budget/probe/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/rq3_depth_controller/scripts"))

RESULTS = ROOT / "experiments/rq4_multiagent_budget/results"
DIFFS = ("easy", "medium", "hard")


def out_dir() -> Path:
    from alc.paths import get_paths

    return get_paths().outputs / "rq4_multiagent_budget" / "probe"


def pick_states(per_diff: int) -> List[Dict[str, Any]]:
    """Reference-path val states of `tune` instances (DECISIONS R4 of RQ3), spread over turns: every k-th state."""
    from build_val_labels import states_path, val_role
    from cache_features import unique_states

    labels = {json.loads(l)["state_hash"]: json.loads(l) for l in
              (ROOT / "experiments/rq3_depth_controller/results/oracle_labels_val.jsonl").read_text().splitlines() if l.strip()}
    out = []
    for d in DIFFS:
        cand = [s for s in unique_states(states_path(), "sokoban") if s["difficulty"] == d and s["kind"] == "reference"
                and val_role(s["instance_id"]) == "tune" and s["state_hash"] in labels]
        k = max(1, len(cand) // per_diff)
        for s in cand[::k][:per_diff]:
            s["correct_at_depth"] = labels[s["state_hash"]]["correct_at_depth"]
            out.append(s)
    return out


def rebuild(s: Dict[str, Any]):
    from alc.sokoban.env import SokobanTask

    t = SokobanTask(strict_seeds=False)
    t.reset(s["seed"], s["difficulty"])
    for a in s["actions_before"]:
        t.apply_action_name(a)
    return t


def candidates(t) -> Dict[str, Optional[str]]:
    from alc.checker.sokoban_solver import ACTION_NAMES, NAME_TO_ACTION

    opt = [ACTION_NAMES[a] for a in t.solver.optimal_actions(t.state)]
    dead, nonopt, bump = None, None, None
    for m in ("Up", "Down", "Left", "Right"):
        if m in opt:
            continue
        ns, moved, _ = t.solver.step(t.state, NAME_TO_ACTION[m])
        if not moved:
            bump = bump or m
        elif t.solver.distance(ns) is None:
            dead = dead or m
        else:
            nonopt = nonopt or m
    bad, kind = (dead, "deadlock") if dead else ((nonopt, "non_optimal") if nonopt else (bump, "bump"))
    return {"good": opt[0] if opt else None, "bad": bad, "bad_kind": kind if bad else None}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-diff", type=int, default=100)
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--policy", default="ouro_sft")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--tag", default=None, help="name of the outputs (default: base / sft / rl from --policy)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    tag = a.tag or {"ouro_base": "base", "ouro_sft": "sft"}.get(a.policy, "rl" if a.policy.startswith("rl/") else Path(a.policy).name)
    states = pick_states(a.per_diff)
    envs = [rebuild(s) for s in states]
    cands = [candidates(t) for t in envs]
    keep = [i for i, c in enumerate(cands) if c["good"] and c["bad"]]
    print(f"{len(states)} states, {len(keep)} with a good and a bad move; bad kinds:",
          {k: sum(1 for i in keep if cands[i]['bad_kind'] == k) for k in ('deadlock', 'non_optimal', 'bump')})
    if a.dry_run:
        return 0
    from alc.models import load_policy
    from alc.multiagent import roles as R
    from alc.rl.generation import sample_actions
    from alc.multiagent.team import _plan_quality

    eng = load_policy(a.policy, device=a.device, depth=4)
    od = out_dir()
    od.mkdir(parents=True, exist_ok=True)
    vrows, prows = [], []
    conts = R.verdict_continuations()
    t0 = time.time()
    for d in a.depths:
        # validator
        ctxs, meta = [], []
        for i in keep:
            for which in ("good", "bad"):
                ctxs.append(R.validator_context(envs[i].obs, envs[i].actions_left(), cands[i][which]))
                meta.append((i, which))
        for k in range(0, len(ctxs), a.batch_size):
            sub = ctxs[k:k + a.batch_size]
            res = eng.logprobs_batch([c for c in sub for _ in conts], [x for _ in sub for x in conts], depth=d)
            for j, (i, which) in enumerate(meta[k:k + a.batch_size]):
                lp = [float(res[2 * j + q].token_logprobs.sum()) for q in range(2)]
                vrows.append({"depth": d, "state_hash": states[i]["state_hash"], "difficulty": states[i]["difficulty"],
                              "which": which, "bad_kind": cands[i]["bad_kind"] if which == "bad" else None,
                              "move": cands[i][which], "verdict": R.VERDICTS[int(lp[1] > lp[0])], "lp_approve": lp[0],
                              "lp_reject": lp[1]})
        # planner
        pctx = [R.planner_context(envs[i].obs, envs[i].actions_left()) for i in keep]
        from alc.interfaces.policy import merge_gen_config
        from alc.rl.rollout import rollout_gen_config

        gen = merge_gen_config(rollout_gen_config(envs[0], temperature=0.0, greedy=True), R.planner_gen_config())
        acts = sample_actions(eng, pctx, gen, depth=d, batch_size=a.batch_size, batched=True, max_batch_tokens=16384)
        for i, o in zip(keep, acts):
            plan = R.parse_plan(o.text)
            prows.append({"depth": d, "state_hash": states[i]["state_hash"], "difficulty": states[i]["difficulty"], "text": o.text,
                          "plan": plan, **_plan_quality(envs[i], plan), "single_move_correct": bool(states[i]["correct_at_depth"][d - 1])})
        print(f"d={d} done, {time.time() - t0:.0f}s", flush=True)
    (od / f"validator_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in vrows))
    (od / f"planner_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in prows))
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"probe_validator_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["depth", "n_states", "approve_good", "reject_bad", "reject_deadlock", "reject_non_optimal", "reject_bump",
                    "balanced_accuracy", "reject_rate"])
        for d in a.depths:
            R_ = [r for r in vrows if r["depth"] == d]
            g = [r for r in R_ if r["which"] == "good"]
            b = [r for r in R_ if r["which"] == "bad"]
            rate = lambda xs, v: (sum(r["verdict"] == v for r in xs) / len(xs)) if xs else float("nan")  # noqa: E731
            ag, rb = rate(g, "APPROVE"), rate(b, "REJECT")
            w.writerow([d, len(g), f"{ag:.3f}", f"{rb:.3f}"] +
                       [f"{rate([r for r in b if r['bad_kind'] == k], 'REJECT'):.3f}" for k in ("deadlock", "non_optimal", "bump")] +
                       [f"{(ag + rb) / 2:.3f}", f"{rate(R_, 'REJECT'):.3f}"])
    with open(RESULTS / f"probe_planner_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["depth", "n_states", "parse_rate", "mean_len", "first_ok", "mean_optimal_prefix", "single_move_acc"])
        for d in a.depths:
            P = [r for r in prows if r["depth"] == d]
            w.writerow([d, len(P), f"{sum(r['len'] > 0 for r in P) / len(P):.3f}", f"{sum(r['len'] for r in P) / len(P):.2f}",
                        f"{sum(r['first_ok'] for r in P) / len(P):.3f}", f"{sum(r['optimal_prefix'] for r in P) / len(P):.2f}",
                        f"{sum(r['single_move_correct'] for r in P) / len(P):.3f}"])
    print((RESULTS / f"probe_validator_{tag}.csv").read_text())
    print((RESULTS / f"probe_planner_{tag}.csv").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
