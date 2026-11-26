#!/usr/bin/env python3
"""Re-check that RQ1's Eval B state file matches oracle_labels_v1 on state_hash; write a manifest.

    python experiments/rq3_depth_controller/scripts/check_label_states.py [--states P] [--labels P] [--out P]

The manifest (``results/label_states_manifest.json``) records line counts, unique hashes,
missing/extra hashes and the sha256 of both files, so later RQ3 results can name the exact
inputs. Exit code 0 = exact match, 3 = mismatch or missing file. Labels v1 are TEST split:
evaluation only, never training data.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "experiments/rq3_depth_controller/results"
DEFAULT_STATES = ROOT / "outputs/rq1_depth_sweep/eval_b_states.jsonl"
DEFAULT_LABELS = ROOT / "experiments/rq1_depth_sweep/results/oracle_labels_v1.jsonl"
EXIT_MISMATCH = 3


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hash_stats(p: Path) -> Tuple[int, set]:
    """(non-empty line count, set of state_hash) — streamed, the states file is ~40 MB."""
    n, hs = 0, set()
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
                hs.add(json.loads(line)["state_hash"])
    return n, hs


def build_manifest(states: Path, labels: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {"created": dt.datetime.now().isoformat(timespec="seconds"),
                           "split": "test", "use": "evaluation only (never training data)", "files": {}}
    sets = {}
    for key, p in (("states", states), ("labels", labels)):
        if not p.exists():
            out["files"][key] = {"path": str(p), "exists": False}
            continue
        n, hs = hash_stats(p)
        sets[key] = hs
        out["files"][key] = {"path": str(p), "exists": True, "lines": n, "unique_state_hash": len(hs),
                             "duplicate_lines": n - len(hs), "bytes": p.stat().st_size, "sha256": sha256(p)}
    if len(sets) == 2:
        missing = sorted(sets["labels"] - sets["states"])
        extra = sorted(sets["states"] - sets["labels"])
        out.update({"labels_missing_from_states": len(missing), "states_not_in_labels": len(extra),
                    "missing_examples": missing[:5], "extra_examples": extra[:5],
                    "match": not missing and not extra})
    else:
        out["match"] = False
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", default=str(DEFAULT_STATES))
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--out", default=str(RESULTS / "label_states_manifest.json"))
    a = ap.parse_args(argv)
    m = build_manifest(Path(a.states), Path(a.labels))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps({k: v for k, v in m.items() if k != "files"}, indent=1))
    for k, f in m["files"].items():
        print(k, {x: f.get(x) for x in ("lines", "unique_state_hash", "sha256", "exists")})
    return 0 if m["match"] else EXIT_MISMATCH


if __name__ == "__main__":
    sys.exit(main())
