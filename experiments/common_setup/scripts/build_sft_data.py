#!/usr/bin/env python3
"""Build the Stage 1 SFT data → ``<outputs>/data/sft/`` (+ manifest with counts and sha256).

    python experiments/common_setup/scripts/build_sft_data.py
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.paths import get_paths  # noqa: E402
from alc.sft.data import build_nestful, build_sokoban, manifest_entry, shuffled_order, write_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="default: <outputs>/data/sft")
    ap.add_argument("--n-sokoban", type=int, default=1000)
    ap.add_argument("--recovery-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out) if args.out else get_paths().outputs / "data" / "sft"
    out.mkdir(parents=True, exist_ok=True)

    soko, soko_stats = build_sokoban(args.n_sokoban, recovery_frac=args.recovery_frac, seed=args.seed)
    print("sokoban examples", len(soko), flush=True)
    nest, nest_stats = build_nestful(recovery_frac=args.recovery_frac, seed=args.seed)
    print("nestful examples", len(nest), flush=True)

    files = {}
    files["sokoban"] = manifest_entry(out / "sokoban.jsonl", write_jsonl(out / "sokoban.jsonl", soko))
    files["nestful"] = manifest_entry(out / "nestful.jsonl", write_jsonl(out / "nestful.jsonl", nest))
    order = shuffled_order(soko + nest, seed=args.seed)
    (out / "order.json").write_text(json.dumps(order))
    files["order"] = manifest_entry(out / "order.json", len(order))

    def breakdown(rows):
        return {
            "examples": len(rows),
            "by_difficulty": dict(collections.Counter(r.difficulty for r in rows)),
            "by_turn_type": dict(collections.Counter(r.turn_type for r in rows)),
            "examples_in_recovery_episodes": sum(r.recovery_episode for r in rows),
        }

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    manifest = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "builder": "experiments/common_setup/scripts/build_sft_data.py",
        "args": vars(args),
        "files": files,
        "sokoban": {**breakdown(soko), **{k: v for k, v in soko_stats.items() if k != "seeds"}},
        "nestful": {**breakdown(nest), **nest_stats},
        "sokoban_seeds": soko_stats["seeds"],
        "format": "one example per turn: §4.2 messages + prefill -> action (loss on action tokens only)",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    small = {k: v for k, v in manifest.items() if k != "sokoban_seeds"}
    (ROOT / "experiments/common_setup/results").mkdir(parents=True, exist_ok=True)
    (ROOT / "experiments/common_setup/results/sft_data_manifest.json").write_text(json.dumps(small, indent=2))
    print(json.dumps(small, indent=2))


if __name__ == "__main__":
    main()
