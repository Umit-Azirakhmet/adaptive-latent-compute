#!/usr/bin/env python3
"""Test-set evaluation of a GRPO checkpoint with the RQ1 harness (RQ2.1 §6).

Runs, as subprocesses (study folders never import each other):

* Evaluation A (full episodes): ``experiments/rq1_depth_sweep/scripts/run_eval_a.py``
* Evaluation B (per-turn, same states as RQ1): ``.../run_eval_b.py`` on RQ1's frozen
  ``eval_b_states.jsonl`` (built if missing)

so results drop straight into the RQ1 / RQ2.2 tables. The condition name is the
checkpoint directory name (= the run id).

    python experiments/rq2_1_qwen_grpo/scripts/eval_checkpoint.py \
        --policy outputs/checkpoints/rq21_qwen_grpo_sokoban_curriculum_s0 --env sokoban
    # the SFT baseline through the same harness (condition "qwen")
    python experiments/rq2_1_qwen_grpo/scripts/eval_checkpoint.py --policy qwen_sft --env all
    # quick check
    python .../eval_checkpoint.py --policy <ckpt> --env sokoban --limit 5 --split val

Outputs: raw JSONL → ``<outputs>/rq2_1_qwen_grpo/eval/``; summaries →
``experiments/rq2_1_qwen_grpo/results/eval/`` (``episode_summary.csv``, ``turn_type_summary.csv``,
``eval_a_*.json``).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.paths import get_paths  # noqa: E402

RQ1 = ROOT / "experiments/rq1_depth_sweep/scripts"
RESULTS = ROOT / "experiments/rq2_1_qwen_grpo/results/eval"


def run(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="checkpoint dir or load_policy name (e.g. qwen_sft)")
    ap.add_argument("--env", default="all", choices=["sokoban", "nestful", "all"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--skip-b", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run Eval A cells that already exist")
    ap.add_argument("--states", default=str(get_paths().outputs / "rq1_depth_sweep" / "eval_b_states.jsonl"),
                    help="Eval B states (RQ1's frozen file, so states are identical across studies)")
    args = ap.parse_args()

    out = get_paths().outputs / "rq2_1_qwen_grpo" / "eval"
    results = RESULTS if args.split == "test" else RESULTS.parent / f"eval_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    common = ["--policy", args.policy, "--split", args.split, "--out", out, "--results-dir", results]
    if args.limit:
        common += ["--limit", args.limit]
    if args.device:
        common += ["--device", args.device]
    if not args.skip_a:
        run([sys.executable, RQ1 / "run_eval_a.py", *common, "--env", args.env, "--difficulty", "all",
             *(["--force"] if args.force else [])])
    if not args.skip_b:
        states = Path(args.states)
        if args.limit:  # quick checks: a throw-away limited state set, never the frozen file
            states = out / f"eval_b_states_{args.split}_limit{args.limit}.jsonl"
            if not states.exists():
                run([sys.executable, RQ1 / "run_eval_b.py", "--build-states", "--split", args.split,
                     "--limit", args.limit, "--out", out, "--states", states])
        elif not states.exists():
            # build the full state set (no --limit) at RQ1's path so every study scores the same states
            run([sys.executable, RQ1 / "run_eval_b.py", "--build-states", "--split", args.split,
                 "--out", states.parent, "--states", states])
        run([sys.executable, RQ1 / "run_eval_b.py", *common, "--env", args.env, "--states", states])


if __name__ == "__main__":
    main()
