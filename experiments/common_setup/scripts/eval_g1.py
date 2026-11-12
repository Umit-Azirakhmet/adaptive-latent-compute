#!/usr/bin/env python3
"""Gate G1 evaluation (01_common_setup §7): val split, greedy, easy Sokoban + 2-call NESTful.

    python experiments/common_setup/scripts/eval_g1.py --policy ouro_sft --depths 1,2,3,4
    python experiments/common_setup/scripts/eval_g1.py --policy qwen_sft
    python experiments/common_setup/scripts/eval_g1.py --policy ouro_base --depths 1,2,3,4

Raw JSONL → ``<outputs>/common_setup/g1/``; summaries → ``experiments/common_setup/results/g1/``.
Metric families are kept separate: ``ragen_sokoban`` and ``nestful_interactive``.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.jsonlog.jsonl_logger import JSONLLogger  # noqa: E402
from alc.models import load_policy  # noqa: E402
from alc.nestful.env import NestfulInteractiveTask  # noqa: E402
from alc.paths import get_paths  # noqa: E402
from alc.rollout import run_episode  # noqa: E402
from alc.sokoban.env import SokobanTask  # noqa: E402
from alc.splits import nestful_ids, sokoban_seeds  # noqa: E402

ENVS = {
    "sokoban_easy": lambda split: (SokobanTask(), sokoban_seeds(split, "easy"), "easy"),
    "nestful_2": lambda split: (NestfulInteractiveTask(), nestful_ids(split, "2"), "2"),
}


def bootstrap_ci(xs, n=2000, seed=0):
    if not xs:
        return [None, None]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(n))
    return [means[int(0.025 * n)], means[int(0.975 * n) - 1]]


def summarize(eps, turns, meta):
    solved = [1.0 if e.solved else 0.0 for e in eps]
    by_type = collections.defaultdict(list)
    for t in turns:
        if t.turn_type and t.correct is not None:
            by_type[t.turn_type].append(1.0 if t.correct else 0.0)
    cc = [e.C_compute for e in eps if e.C_compute is not None]
    return {
        **meta,
        "n_episodes": len(eps),
        "success_rate": statistics.mean(solved) if solved else None,
        "success_ci95": bootstrap_ci(solved),
        "valid_format_rate": statistics.mean([1.0 if t.valid_format else 0.0 for t in turns]) if turns else None,
        "per_turn_accuracy": statistics.mean([1.0 if t.correct else 0.0 for t in turns]) if turns else None,
        "per_turn_accuracy_by_type": {k: {"acc": statistics.mean(v), "n": len(v)} for k, v in sorted(by_type.items())},
        "mean_turns": statistics.mean([e.turns for e in eps]),
        "mean_tokens_gen": statistics.mean([e.tokens_gen for e in eps]),
        "mean_tokens_prefill": statistics.mean([e.tokens_prefill for e in eps]),
        "mean_flops": statistics.mean([e.flops_estimate for e in eps]),
        "mean_latency_s": statistics.mean([e.latency_s for e in eps]),
        "mean_C_compute": statistics.mean(cc) if cc else None,
        "echo_trap_rate": statistics.mean([1.0 if _echo(e, turns) else 0.0 for e in eps]),
    }


def _echo(ep, turns):
    acts = [t.action.strip() for t in turns if t.sample_id == ep.sample_id]
    run = best = 1
    for a, b in zip(acts, acts[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best >= 4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--depths", default="4")
    ap.add_argument("--envs", default="sokoban_easy,nestful_2")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--results-dir", default=str(ROOT / "experiments/common_setup/results/g1"))
    args = ap.parse_args()

    depths = [int(d) for d in args.depths.split(",")]
    eng = load_policy(args.policy, device=args.device, depth=depths[0])
    raw_dir = get_paths().outputs / "common_setup" / "g1"
    raw_dir.mkdir(parents=True, exist_ok=True)
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    for d in (depths if eng.supports_depth else [1]):
        eng.set_depth(d) if eng.supports_depth else None
        for env_name in args.envs.split(","):
            env, ids, diff = ENVS[env_name](args.split)
            ids = ids[: args.limit] if args.limit else ids
            dtag = f"_d{d}" if eng.supports_depth else ""
            run_id = f"c0_{args.policy}_{env_name}_{args.split}{dtag}{args.tag}"
            meta = {"run_id": run_id, "policy": args.policy, "family": eng.family, "env": env_name,
                    "split": args.split, "depth": d if eng.supports_depth else None, "gpu": eng.gpu,
                    "metric_family": "ragen_sokoban" if env_name.startswith("sokoban") else "nestful_interactive",
                    "adapter": getattr(eng, "adapter_path", None)}
            eps, turns = [], []
            t0 = time.time()
            with JSONLLogger(str(raw_dir / f"{run_id}.jsonl")) as lg:
                for i, sid in enumerate(ids):
                    ep, tr = run_episode(eng, env, sid, diff, logger=lg,
                                         run_meta={"run_id": run_id, "study": "common_setup", "split": args.split,
                                                   "method": "sft" if "sft" in args.policy else "base"})
                    eps.append(ep)
                    turns.extend(tr)
                    if (i + 1) % 50 == 0:
                        print(f"{run_id}: {i + 1}/{len(ids)} success so far "
                              f"{sum(e.solved for e in eps) / len(eps):.3f}", flush=True)
            s = summarize(eps, turns, meta)
            s["wall_time_s"] = time.time() - t0
            (res_dir / f"{run_id}.json").write_text(json.dumps(s, indent=2))
            print(json.dumps({k: s[k] for k in ("run_id", "n_episodes", "success_rate", "success_ci95",
                                                "valid_format_rate", "per_turn_accuracy", "mean_tokens_gen",
                                                "mean_flops", "mean_latency_s")}), flush=True)


if __name__ == "__main__":
    main()
