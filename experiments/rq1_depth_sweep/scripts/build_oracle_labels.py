#!/usr/bin/env python3
"""RQ1 §5 — oracle depth labels from Evaluation B turns (ouro_sft d=1..4).

    python experiments/rq1_depth_sweep/scripts/build_oracle_labels.py \\
        --turns outputs/rq1_depth_sweep/rq1_turns.jsonl

Writes ``results/oracle_labels_v1.jsonl`` and prints non-monotonic rates.
Marks ``oracle_labels_v1`` ready in ``artifacts/registry.yaml``.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "experiments/rq1_depth_sweep/results"
DEPTH_CONDS = {f"ouro_d{d}": d for d in (1, 2, 3, 4)}


def load_turns(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()
            and json.loads(l).get("record_type", "rq1_turn") in ("rq1_turn", None, "rq1_turn")]


def oracle_depth(correct_at: List[bool]) -> Any:
    for i, ok in enumerate(correct_at):
        if ok:
            return i + 1
    return "none"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", default=str(ROOT / "outputs/rq1_depth_sweep/rq1_turns.jsonl"))
    ap.add_argument("--out", default=str(RESULTS / "oracle_labels_v1.jsonl"))
    args = ap.parse_args()

    turns = [json.loads(l) for l in Path(args.turns).read_text().splitlines() if l.strip()]
    # Group by state_hash × ouro_d*
    by_state: Dict[str, Dict[int, Dict[str, Any]]] = collections.defaultdict(dict)
    meta: Dict[str, Dict[str, Any]] = {}
    for t in turns:
        cond = t.get("condition")
        if cond not in DEPTH_CONDS:
            continue
        d = DEPTH_CONDS[cond]
        sh = t["state_hash"]
        by_state[sh][d] = t
        meta[sh] = t

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = []
    nonmono_pairs = collections.Counter()  # (lo, hi) -> count
    nonmono_by_type = collections.Counter()
    total = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for sh, by_d in by_state.items():
            if not all(d in by_d for d in (1, 2, 3, 4)):
                continue
            correct = [bool(by_d[d]["correct"]) for d in (1, 2, 3, 4)]
            od = oracle_depth(correct)
            m = meta[sh]
            rec = {
                "env": m["env"],
                "instance_id": m["instance_id"],
                "turn_idx": m["turn_idx"],
                "turn_type": m["turn_type"],
                "difficulty": m["difficulty"],
                "state_hash": sh,
                "correct_at_depth": correct,
                "oracle_depth": od,
            }
            f.write(json.dumps(rec) + "\n")
            labels.append(rec)
            total += 1
            # Non-monotonic: correct at lower, wrong at higher
            for lo in range(4):
                for hi in range(lo + 1, 4):
                    if correct[lo] and not correct[hi]:
                        nonmono_pairs[(lo + 1, hi + 1)] += 1
                        nonmono_by_type[(m["turn_type"], lo + 1, hi + 1)] += 1

    # Non-monotonic rate: fraction of states with any such pair
    n_nonmono = sum(1 for lab in labels if any(
        lab["correct_at_depth"][lo] and not lab["correct_at_depth"][hi]
        for lo in range(4) for hi in range(lo + 1, 4)
    ))
    summary = {
        "n_states": total,
        "nonmonotonic_states": n_nonmono,
        "nonmonotonic_rate": (n_nonmono / total) if total else None,
        "nonmonotonic_by_depth_pair": {f"d{a}_ok_d{b}_wrong": c for (a, b), c in sorted(nonmono_pairs.items())},
        "nonmonotonic_by_turn_type_pair": {
            f"{tt}|d{a}_ok_d{b}_wrong": c for (tt, a, b), c in sorted(nonmono_by_type.items())
        },
        "oracle_depth_hist": dict(collections.Counter(str(l["oracle_depth"]) for l in labels)),
        "fraction_need_depth_gt_1": (
            sum(1 for l in labels if l["oracle_depth"] not in (1, "none")) / total if total else None
        ),
    }
    (RESULTS / "oracle_nonmonotonic.json").write_text(json.dumps(summary, indent=2))
    # Also a CSV-friendly nonmono table for the report
    import csv
    with open(RESULTS / "rq1_nonmonotonic.csv", "w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=["scope", "key", "count", "rate"])
        w.writeheader()
        w.writerow({"scope": "overall", "key": "any_nonmono", "count": n_nonmono,
                    "rate": summary["nonmonotonic_rate"]})
        for (a, b), c in sorted(nonmono_pairs.items()):
            w.writerow({"scope": "depth_pair", "key": f"d{a}_ok_d{b}_wrong", "count": c,
                        "rate": c / total if total else None})
        by_tt = collections.Counter()
        for lab in labels:
            tt = lab["turn_type"]
            if any(lab["correct_at_depth"][lo] and not lab["correct_at_depth"][hi]
                   for lo in range(4) for hi in range(lo + 1, 4)):
                by_tt[tt] += 1
        tt_n = collections.Counter(l["turn_type"] for l in labels)
        for tt, c in sorted(by_tt.items()):
            w.writerow({"scope": "turn_type", "key": tt, "count": c,
                        "rate": c / tt_n[tt] if tt_n[tt] else None})

    # Mark registry ready
    reg_path = ROOT / "artifacts/registry.yaml"
    text = reg_path.read_text()
    if "oracle_labels_v1:" in text:
        import re
        text = re.sub(
            r"oracle_labels_v1:.*",
            "oracle_labels_v1:  {owner: Umit,  path: experiments/rq1_depth_sweep/results/oracle_labels_v1.jsonl, status: ready}",
            text,
        )
        if "gate_summary" not in text:
            text += (
                "\ngate_summary:       {owner: Umit,  path: experiments/rq1_depth_sweep/results/gate_summary.csv, status: ready}\n"
            )
        else:
            text = re.sub(
                r"gate_summary:.*",
                "gate_summary:       {owner: Umit,  path: experiments/rq1_depth_sweep/results/gate_summary.csv, status: ready}",
                text,
            )
        reg_path.write_text(text)
    print(json.dumps(summary, indent=2))
    print(f"wrote {total} labels → {out_path}")


if __name__ == "__main__":
    main()
