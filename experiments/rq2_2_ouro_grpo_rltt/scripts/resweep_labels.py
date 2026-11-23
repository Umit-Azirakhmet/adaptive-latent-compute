#!/usr/bin/env python3
"""Stage 4 (RQ2.2 §6) — RQ1 Evaluation B on ``best_ouro`` at d = 1..4 → ``results/oracle_labels_v2.jsonl``.

    python experiments/rq2_2_ouro_grpo_rltt/scripts/resweep_labels.py [--env sokoban nestful] [--dry-run]

1. reads ``results/best_ouro.json`` (select_best.py); a G4 failure (best = ouro_sft) means RQ3 uses
   ``oracle_labels_v1``: nothing is swept and nothing is written (exit 0);
2. needs RQ1's frozen state file ``<outputs>/rq1_depth_sweep/eval_b_states.jsonl`` (``--states``).
   It is **never rebuilt here**: if missing, or if its state hashes are not exactly those of
   ``oracle_labels_v1.jsonl``, the script reports it and exits with code 3;
3. runs ``run_eval_b.py`` for d = 1..4 through :mod:`eval_depths` (same per-label directories, so a
   finished Eval B from eval_depths.py is reused);
4. builds labels in the v1 format from those turns (``oracle_depth`` = smallest correct depth, or
   "none"), plus ``oracle_labels_v2_meta.json`` (policies, sha256 of the states file, non-monotonic
   rates). RQ1's ``build_oracle_labels.py`` is not used: it overwrites RQ1's own result files and
   the registry.

Caveat carried over from RQ1: Eval B judges d = 1 more leniently than Eval A, so d = 1 labels are
optimistic (recorded in the meta file).
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from alc.paths import get_paths  # noqa: E402
from eval_depths import check_label_policy, label_dirs, run_eval_b_cell  # noqa: E402  (same study)

STUDY = "rq2_2_ouro_grpo_rltt"
RESULTS = ROOT / "experiments" / STUDY / "results"
V1 = ROOT / "experiments/rq1_depth_sweep/results/oracle_labels_v1.jsonl"
DEPTHS = (1, 2, 3, 4)
EXIT_MISSING = 3


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_states(states_path: Path, v1_path: Path) -> List[str]:
    """Problems with the states file relative to RQ1's v1 labels (empty list = fine)."""
    if not states_path.exists():
        return [f"MISSING {states_path}: RQ1's frozen Eval B state file is not on this machine "
                "(not rebuilt on purpose; get it from Umit and pass --states)"]
    if not v1_path.exists():
        return [f"MISSING {v1_path}: cannot verify that the states are RQ1's frozen ones"]
    have = {s["state_hash"] for s in read_jsonl(states_path)}
    v1 = {r["state_hash"] for r in read_jsonl(v1_path)}
    if have != v1:
        return [f"{states_path} is not the state set behind oracle_labels_v1: "
                f"{len(v1 - have)} v1 states missing, {len(have - v1)} extra"]
    return []


def oracle_depth(correct: List[bool]) -> Any:
    return next((i + 1 for i, ok in enumerate(correct) if ok), "none")


def build_labels(turns_by_depth: Dict[int, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """v1-format labels; only states scored at all four depths. Duplicate rows are an error."""
    by: Dict[str, Dict[int, Dict[str, Any]]] = collections.defaultdict(dict)
    for d, turns in turns_by_depth.items():
        for t in turns:
            sh = t["state_hash"]
            if d in by[sh]:
                raise ValueError(f"duplicate Eval B row for state {sh} at depth {d}")
            if int(t["depth"]) != d or t["condition"] != f"ouro_d{d}":
                raise ValueError(f"row {sh} has depth {t['depth']} / condition {t['condition']}, expected d={d}")
            by[sh][d] = t
    out = []
    for sh, m in by.items():
        if not all(d in m for d in DEPTHS):
            continue
        c = [bool(m[d]["correct"]) for d in DEPTHS]
        t = m[DEPTHS[-1]]
        out.append({"env": t["env"], "instance_id": t["instance_id"], "turn_idx": t["turn_idx"],
                    "turn_type": t["turn_type"], "difficulty": t["difficulty"], "state_hash": sh,
                    "correct_at_depth": c, "oracle_depth": oracle_depth(c)})
    return out


def summarize(labels: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(labels)
    nonmono = sum(any(l["correct_at_depth"][a] and not l["correct_at_depth"][b]
                      for a in range(4) for b in range(a + 1, 4)) for l in labels)
    return {"n_states": n, "nonmonotonic_states": nonmono, "nonmonotonic_rate": nonmono / n if n else None,
            "oracle_depth_hist": dict(collections.Counter(str(l["oracle_depth"]) for l in labels)),
            "accuracy_at_depth": {d: (sum(l["correct_at_depth"][d - 1] for l in labels) / n if n else None)
                                  for d in DEPTHS}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--best", default=str(RESULTS / "best_ouro.json"))
    ap.add_argument("--env", nargs="+", default=["sokoban", "nestful"], choices=["sokoban", "nestful"])
    ap.add_argument("--states", default=None)
    ap.add_argument("--out", default=str(RESULTS / "oracle_labels_v2.jsonl"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true", help="re-run finished Eval B cells")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    best_path = Path(args.best)
    if not best_path.exists():
        print(f"MISSING {best_path}: run select_best.py first")
        return EXIT_MISSING
    best = json.loads(best_path.read_text())["per_env"]
    todo = {}
    for env in args.env:
        r = best.get(env)
        if not r or r["status"] not in ("ok", "provisional", "g4_fail"):
            print(f"{env}: no usable selection (status={r and r['status']})")
            return EXIT_MISSING
        if r["status"] == "g4_fail":
            print(f"{env}: Gate G4 failed -> ouro_sft + oracle_labels_v1 (nothing to sweep)")
        elif r["status"] == "provisional":
            print(f"{env}: selection is PROVISIONAL (an unfinished candidate); not sweeping. "
                  "Finish the runs and re-run select_best.py")
            return EXIT_MISSING
        elif str(r.get("tie_break", "")).startswith("UNRESOLVED"):
            print(f"{env}: tie-break UNRESOLVED; run the depth-1/2 val sweep and re-run select_best.py")
            return EXIT_MISSING
        else:
            todo[env] = r["best"]
    if not todo:
        return 0

    states = Path(args.states) if args.states else get_paths().outputs / "rq1_depth_sweep" / "eval_b_states.jsonl"
    problems = check_states(states, V1)
    if problems:
        for p in problems:
            print(p)
        return EXIT_MISSING

    turns_by_depth: Dict[int, List[Dict[str, Any]]] = {d: [] for d in DEPTHS}
    for env, b in todo.items():
        results, raw = label_dirs(b["label"], "test")
        check_label_policy(results, b["policy"])
        ns = SimpleNamespace(policy=b["policy"], env=env, split="test", limit=None, device=args.device,
                             force=args.force, dry_run=args.dry_run)
        for d in DEPTHS:
            run_eval_b_cell(ns, results, raw, d, states, env)
            if not args.dry_run:
                turns_by_depth[d] += read_jsonl(raw / "eval_b" / f"d{d}_{env}" / "rq1_turns.jsonl")
    if args.dry_run:
        return 0
    labels = build_labels(turns_by_depth)
    want = {s["state_hash"] for s in read_jsonl(states) if s["env"] in todo}
    missing = want - {l["state_hash"] for l in labels}
    if missing:
        print(f"INCOMPLETE: {len(missing)} of {len(want)} states have no label at all four depths; nothing written")
        return EXIT_MISSING
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(l) + "\n" for l in labels))
    meta = {"created": dt.datetime.now().isoformat(timespec="seconds"), "policies": todo,
            "states_file": str(states), "states_sha256": sha256(states), "envs": sorted(todo),
            "caveat": "Eval B scores d=1 more leniently than Eval A (RQ1): d=1 labels are optimistic",
            "summary": {"all": summarize(labels), **{e: summarize([l for l in labels if l["env"] == e]) for e in todo}}}
    out.with_name("oracle_labels_v2_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta["summary"], indent=1))
    print(f"wrote {len(labels)} labels -> {out}\nthen mark oracle_labels_v2 / best_ouro ready in artifacts/registry.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
