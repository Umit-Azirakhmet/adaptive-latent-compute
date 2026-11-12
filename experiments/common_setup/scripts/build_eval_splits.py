#!/usr/bin/env python3
"""Build and freeze the Stage 0 evaluation splits (01_common_setup §3).

Writes ``configs/common/eval_splits.yaml`` (frozen; never changed afterwards) and
``experiments/common_setup/results/eval_splits.json`` (counts + filter statistics).

Sokoban: val seeds 100,000–100,499 and test 200,000–200,999 per difficulty, keeping
seeds that are reproducible (no RAGEN re-seed) and solvable with BFS-optimal length in
1..max_turns. Train = seeds 0–99,999 filtered by the same rule on the fly.

NESTful: executable subset (see ``alc.nestful.replay``), stratified 70/10/20 by
gold-length bucket 2 / 3 / 4+, shuffled with a fixed seed.

    python experiments/common_setup/scripts/build_eval_splits.py
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.nestful.official_eval import load_nestful_samples  # noqa: E402
from alc.nestful.paths import NESTFUL_DATA  # noqa: E402
from alc.nestful.replay import difficulty_bucket, max_turns_for, replay_all  # noqa: E402
from alc.sokoban.env import LEVELS, inspect_seed  # noqa: E402

SOKOBAN_RANGES = {"train": (0, 99_999), "val": (100_000, 100_499), "test": (200_000, 200_999)}
NESTFUL_FRACTIONS = {"train": 0.7, "val": 0.1, "test": 0.2}
SPLIT_SEED = 20261111


def sokoban_splits():
    out, stats = {}, {}
    for diff in LEVELS:
        out[diff], stats[diff] = {}, {}
        for split in ("val", "test"):
            lo, hi = SOKOBAN_RANGES[split]
            rows = [inspect_seed(s, diff) for s in range(lo, hi + 1)]
            keep = [r["seed"] for r in rows if r["usable"]]
            lens = [r["optimal_len"] for r in rows if r["usable"]]
            out[diff][split] = keep
            stats[diff][split] = {
                "candidates": len(rows),
                "kept": len(keep),
                "rejected_reseeded": sum(r["reseeded"] for r in rows),
                "rejected_unsolvable_or_too_long": sum((not r["reseeded"]) and not r["usable"] for r in rows),
                "optimal_len_mean": sum(lens) / max(1, len(lens)),
                "optimal_len_max": max(lens) if lens else None,
                "optimal_len_hist": dict(sorted(collections.Counter(lens).items())),
            }
            print(diff, split, stats[diff][split]["kept"], "/", len(rows), flush=True)
    return out, stats


def nestful_splits():
    samples = load_nestful_samples()
    reps = replay_all(samples)
    reasons = collections.Counter(r.reason for r in reps)
    ok = [s for s, r in zip(samples, reps) if r.ok]
    by_bucket = collections.defaultdict(list)
    for s in ok:
        by_bucket[difficulty_bucket(len(s.gold_output))].append(s.sample_id)
    rng = random.Random(SPLIT_SEED)
    splits = {"train": {}, "val": {}, "test": {}}
    for b in ("2", "3", "4+"):
        ids = sorted(by_bucket[b])
        rng.shuffle(ids)
        n = len(ids)
        n_val, n_test = round(n * NESTFUL_FRACTIONS["val"]), round(n * NESTFUL_FRACTIONS["test"])
        splits["val"][b] = sorted(ids[:n_val])
        splits["test"][b] = sorted(ids[n_val : n_val + n_test])
        splits["train"][b] = sorted(ids[n_val + n_test :])
    stats = {
        "total_instances": len(samples),
        "filter_reasons": dict(reasons),
        "executable": len(ok),
        "executable_by_bucket": {b: len(by_bucket[b]) for b in ("2", "3", "4+")},
        "counts": {sp: {b: len(v) for b, v in d.items()} for sp, d in splits.items()},
    }
    print(json.dumps(stats, indent=1), flush=True)
    return splits, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-yaml", default=str(ROOT / "configs/common/eval_splits.yaml"))
    ap.add_argument("--out-json", default=str(ROOT / "experiments/common_setup/results/eval_splits.json"))
    args = ap.parse_args()

    nest, nest_stats = nestful_splits()
    soko, soko_stats = sokoban_splits()
    frozen = {
        "frozen": dt.date.today().isoformat(),
        "note": "Frozen in Stage 0 (master plan §10). Never edit; tune on val, report on test.",
        "builder": "experiments/common_setup/scripts/build_eval_splits.py",
        "sokoban": {
            "levels": {k: {"dim_room": list(v.dim_room), "num_boxes": v.num_boxes, "search_depth": v.search_depth,
                           "max_turns": v.max_turns} for k, v in LEVELS.items()},
            "filter": "no RAGEN re-seed fallback and 1 <= BFS-optimal length <= max_turns",
            "train": {"seed_range": list(SOKOBAN_RANGES["train"]), "filter": "same rule, applied on the fly"},
            "val": soko and {d: soko[d]["val"] for d in soko},
            "test": soko and {d: soko[d]["test"] for d in soko},
        },
        "nestful": {
            "data": str(NESTFUL_DATA.relative_to(ROOT)),
            "subset": "executable (single-output tools, gold executes, final == gold_answer)",
            "buckets": "gold length 2 / 3 / 4+",
            "max_turns": "gold length + 3",
            "split_seed": SPLIT_SEED,
            "fractions": NESTFUL_FRACTIONS,
            **nest,
        },
    }
    Path(args.out_yaml).write_text(
        "# GENERATED by experiments/common_setup/scripts/build_eval_splits.py — frozen, do not edit.\n"
        + yaml.safe_dump(frozen, sort_keys=False, default_flow_style=None, width=120, allow_unicode=True)
    )
    summary = {
        "sokoban": {d: {sp: soko_stats[d][sp] for sp in soko_stats[d]} for d in soko_stats},
        "sokoban_train_seed_range": SOKOBAN_RANGES["train"],
        "nestful": nest_stats,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print("wrote", args.out_yaml, args.out_json)


if __name__ == "__main__":
    main()
