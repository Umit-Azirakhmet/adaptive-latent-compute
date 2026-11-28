#!/usr/bin/env python3
"""Annotate Eval B states with ground-truth structure used by the detailed analysis.

Sokoban: full set of optimal actions (BFS solver), distance-to-solve, push flag, perturbation.
NESTful: the gold function-name chain of the instance (to classify wrong-function errors).

Needs the `alc` env (gym + RAGEN). The vendor checkouts can live elsewhere:

    RAGEN_ROOT=/path/to/RAGEN PYTHONPATH=. python experiments/rq1_depth_sweep/analysis/annotate_states.py \
        --nestful-data /path/to/NESTFUL/data_v2/nestful_data.jsonl

Writes results/rq1_state_annotations.jsonl (one row per unique state_hash).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=str(ROOT / "outputs/rq1_depth_sweep/eval_b_states.jsonl"))
    ap.add_argument("--nestful-data", default=str(ROOT / "third_party/NESTFUL/data_v2/nestful_data.jsonl"))
    ap.add_argument("--out", default=str(HERE.parent / "results/rq1_state_annotations.jsonl"))
    a = ap.parse_args()

    from alc.checker.sokoban import SokobanChecker
    from alc.checker.sokoban_solver import ACTION_NAMES, SokobanState

    chains = {}
    for line in open(a.nestful_data):
        d = json.loads(line)
        chains[d["sample_id"]] = [c["name"] for c in d["output"]]

    ck, solvers, seen, n = SokobanChecker(), {}, set(), 0
    with open(a.out, "w") as out:
        for line in open(a.states):
            r = json.loads(line)
            if r["state_hash"] in seen:
                continue
            seen.add(r["state_hash"])
            row = {"state_hash": r["state_hash"], "env": r["env"]}
            if r["env"] == "sokoban":
                key = (int(r["seed"]), r["difficulty"])
                if key not in solvers:
                    solver, _, _, env = ck._start(key)
                    env.close()
                    solvers[key] = solver
                solver = solvers[key]
                s = SokobanState(player=tuple(r["checker"]["player"]),
                                 boxes=frozenset(tuple(b) for b in r["checker"]["boxes"]))
                oa = solver.optimal_actions(s)
                row.update(opt=[ACTION_NAMES[x] for x in oa], dist=solver.distance(s),
                           push=any(solver.is_push(s, x) for x in oa),
                           mistake_action=(r.get("mistake") or {}).get("action"),
                           grid=solver.render(s))
            else:
                row.update(gold_chain=chains.get(r["instance_id"]), matched=r.get("matched"),
                           expected=r.get("expected"), mistake=r.get("mistake"))
            out.write(json.dumps(row) + "\n")
            n += 1
    print("annotated", n, "->", a.out)


if __name__ == "__main__":
    main()
