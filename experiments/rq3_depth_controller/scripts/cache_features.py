#!/usr/bin/env python3
"""Cache loop-1 controller features for a state file (RQ3 spec §4 "Caching").

    python experiments/rq3_depth_controller/scripts/cache_features.py \
        --states outputs/rq1_depth_sweep/eval_b_states.jsonl --name test_v1 [--policy ouro_sft] [--env sokoban]

Writes ``<outputs>/rq3_depth_controller/features/<name>/`` (meta.json + shards; resumable: states already
cached are skipped). Prompts are RQ1's saved messages, checked against their prompt hash
(``run_eval_b.rebuild_context``). Inference only, one depth-1 forward per state.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/rq1_depth_sweep/scripts"))

from alc.controller.cache import FeatureCache, engine_meta  # noqa: E402
from alc.controller.features import loop1_features  # noqa: E402
from alc.paths import get_paths  # noqa: E402


def feature_dir(name: str) -> Path:
    if not name or "/" in name or name.startswith("."):
        raise ValueError(f"bad cache name {name!r}")
    return get_paths().outputs / "rq3_depth_controller" / "features" / name


def unique_states(path: Path, env: Optional[str] = None) -> List[Dict[str, Any]]:
    """States in file order, first occurrence per state_hash (RQ1's file has 23 duplicate lines)."""
    seen, out = set(), []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            s = json.loads(line)
            if (env and s["env"] != env) or s["state_hash"] in seen:
                continue
            seen.add(s["state_hash"])
            out.append(s)
    return out


def run(engine: Any, states: List[Dict[str, Any]], cache: FeatureCache, *, shard: int = 512, batch_size: int = 8,
        max_batch_tokens: Optional[int] = None, log=print) -> int:
    from run_eval_b import rebuild_context

    cache.init(engine_meta(engine))
    done = cache.done_hashes()
    todo = [s for s in states if s["state_hash"] not in done]
    log(f"{len(states)} states, {len(done)} cached, {len(todo)} to do")
    t0 = time.time()
    for k in range(0, len(todo), shard):
        part = todo[k:k + shard]
        ctxs = [rebuild_context(s) for s in part]
        f = loop1_features(engine, ctxs, batch_size=batch_size, max_batch_tokens=max_batch_tokens)
        cache.append([s["state_hash"] for s in part], f)
        n = k + len(part)
        el = time.time() - t0
        log(f"{n}/{len(todo)}  {el:.0f}s  eta {el / n * (len(todo) - n):.0f}s", flush=True)
    return len(todo)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", required=True)
    ap.add_argument("--name", required=True, help="cache dir name under outputs/rq3_depth_controller/features")
    ap.add_argument("--policy", default="ouro_sft")
    ap.add_argument("--env", default=None, choices=[None, "sokoban", "nestful"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-batch-tokens", type=int, default=32768)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    states = unique_states(Path(a.states), a.env)[: a.limit]
    out = feature_dir(a.name)
    print(f"{len(states)} unique states -> {out}")
    if a.dry_run:
        return 0
    from alc.models import load_policy

    eng = load_policy(a.policy, device=a.device, depth=4)
    run(eng, states, FeatureCache(out), batch_size=a.batch_size, max_batch_tokens=a.max_batch_tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
