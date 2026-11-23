#!/usr/bin/env python3
"""RQ2.2 §6 — choose the best Ouro checkpoint (Gate G4) → ``results/best_ouro.json``.

    best = argmax over {Ouro GRPO, Ouro RLTT} of val success at depth 4   (per env)
    tie within the 95% CI → the one with higher val success at depths 1–2
    neither beats ouro_sft (G4 fails) → ouro_sft + oracle_labels_v1 (fallback (a))

Sources (only executed runs; nothing is imputed):

* val success at d = 4: the last greedy validation row of each *finished* run
  (``<outputs>/rq2_2_ouro_grpo_rltt/<run_id>/{val_log.jsonl,summary.json}``); the step-0 row is ouro_sft on
  the same val episodes. A run is finished when ``summary.json`` exists and the last val row is at
  its last step; unfinished runs are listed and not eligible.
* tie-break at d = 1, 2: ``results/eval_val/<method>_<env>/episode_summary.csv``
  (``eval_depths.py --split val --depths 1 2 --skip-gate --skip-b``), pooled over difficulties.

The adapters are trained per env, so the choice is made per env (DECISIONS D8).

    python experiments/rq2_2_ouro_grpo_rltt/scripts/select_best.py [--seed 0] [--env sokoban nestful]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.paths import get_paths  # noqa: E402

STUDY = "rq2_2_ouro_grpo_rltt"
RESULTS = ROOT / "experiments" / STUDY / "results"
METHODS = ("grpo", "rltt")  # the linear-weight ablation is not a candidate (spec §6)
Z95 = 1.959964


def run_id_for(method: str, env: str, seed: int) -> str:
    return f"rq22_ouro_{method}_{env}_curriculum_s{seed}"


def label_for(method: str, env: str, seed: int) -> str:
    """eval_depths.py label of this checkpoint."""
    return f"{method}_{env}" + ("" if seed == 0 else f"_s{seed}")


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def load_candidate(outputs: Path, method: str, env: str, seed: int) -> Dict[str, Any]:
    rid = run_id_for(method, env, seed)
    d = outputs / STUDY / rid
    c: Dict[str, Any] = {"method": method, "env": env, "seed": seed, "run_id": rid, "label": label_for(method, env, seed),
                         "finished": False}
    val = read_jsonl(d / "val_log.jsonl")
    summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else None
    if summ is None or not val:
        c["reason"] = "no summary.json / val_log.jsonl (run not finished)"
        return c
    last, first = val[-1], val[0]
    c["checkpoint"] = summ.get("checkpoint")
    c["steps"] = summ.get("steps")
    if int(last["step"]) != int(summ.get("steps", -1)):
        c["reason"] = f"last val row is step {last['step']}, run ended at step {summ.get('steps')}"
        return c
    c.update(finished=True, val_success=float(last["success_rate"]), val_n=int(last["episodes"]))
    if int(first["step"]) == 0:
        c["sft_success"], c["sft_n"] = float(first["success_rate"]), int(first["episodes"])
    return c


def depth12_val_success(results: Path, label: str, env: str) -> Optional[float]:
    """Pooled val success at depths 1 and 2 (gate off, unconstrained) from eval_depths.py."""
    p = results / "eval_val" / label / "episode_summary.csv"
    if not p.exists():
        return None
    tot = {1: [0.0, 0], 2: [0.0, 0]}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("env") != env or r.get("split") != "val" or r.get("condition") not in ("ouro_d1", "ouro_d2"):
                continue
            d = int(r["condition"][-1])
            n = int(r["n_episodes"])
            tot[d][0] += float(r["success_rate"]) * n
            tot[d][1] += n
    if not all(n for _, n in tot.values()):
        return None
    return sum(s / n for s, n in tot.values()) / 2


def diff_ci(p1: float, n1: int, p2: float, n2: int) -> float:
    """Half-width of the 95% CI of a difference of two independent proportions."""
    return Z95 * math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)


def choose(cands: List[Dict[str, Any]], results: Path, env: str) -> Dict[str, Any]:
    """Apply the spec §6 rule to the candidates of one env (pure; no file writes)."""
    out: Dict[str, Any] = {"env": env, "candidates": cands, "notes": []}
    ok = [c for c in cands if c["finished"]]
    if len(ok) < len(cands):
        out["notes"].append("not eligible: " + "; ".join(f"{c['run_id']} ({c.get('reason')})" for c in cands
                                                          if not c["finished"]))
    out["all_candidates_finished"] = len(ok) == len(cands) and bool(cands)
    if not ok:
        out.update(status="no_finished_runs", best=None)
        return out
    sfts = [(c["sft_success"], c["sft_n"]) for c in ok if "sft_success" in c]
    if not sfts:
        out.update(status="no_sft_baseline", best=None)
        out["notes"].append("no step-0 (SFT) val row in any finished run; cannot check Gate G4")
        return out
    if len({s for s in sfts}) > 1:
        out["notes"].append(f"step-0 SFT val differs between runs: {sfts} (expected identical greedy val)")
    sft_p, sft_n = sfts[0]
    ok = sorted(ok, key=lambda c: -c["val_success"])
    best = ok[0]
    out["tie"] = False
    if len(ok) > 1:
        second = ok[1]
        hw = diff_ci(best["val_success"], best["val_n"], second["val_success"], second["val_n"])
        out["diff"], out["diff_ci95_halfwidth"] = best["val_success"] - second["val_success"], hw
        if best["val_success"] - second["val_success"] <= hw:
            out["tie"] = True
            d12 = {c["method"]: depth12_val_success(results, c["label"], env) for c in (best, second)}
            out["depth12_val_success"] = d12
            if all(v is not None for v in d12.values()):
                best = max((best, second), key=lambda c: (d12[c["method"]], c["val_success"]))
                out["tie_break"] = "higher val success at depths 1-2"
            else:
                out["tie_break"] = "UNRESOLVED: no depth-1/2 val sweep; kept the higher val success at d=4"
                out["notes"].append("run eval_depths.py --split val --depths 1 2 --skip-gate --skip-b for both, re-run")
    out["sft_val_success"], out["sft_n"] = sft_p, sft_n
    # G4 is about whether EITHER method beats the SFT model (spec §6), not only the tie-break winner.
    beats = [c for c in ok if c["val_success"] > sft_p]
    out["g4_pass"] = bool(beats)
    out["g4_significant"] = any(c["val_success"] - sft_p > diff_ci(c["val_success"], c["val_n"], sft_p, sft_n)
                                for c in beats)
    if not beats:
        out.update(status="g4_fail", best={"method": "sft", "policy": "ouro_sft", "labels": "oracle_labels_v1"})
        return out
    if best not in beats:
        out["notes"].append(f"tie-break winner {best['run_id']} does not beat ouro_sft; using the best that does")
        best = beats[0]
    out.update(status="ok" if out["all_candidates_finished"] else "provisional",
               best={"method": best["method"], "run_id": best["run_id"], "label": best["label"],
                     "policy": best["checkpoint"], "val_success_d4": best["val_success"],
                     "labels": "oracle_labels_v2 (resweep_labels.py)"})
    return out


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env", nargs="+", default=["sokoban", "nestful"], choices=["sokoban", "nestful"])
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--out", default=None, help="default: <results>/best_ouro.json")
    args = ap.parse_args(argv)
    results = Path(args.results)
    outputs = get_paths().outputs
    rec: Dict[str, Any] = {"created": dt.datetime.now().isoformat(timespec="seconds"), "seed": args.seed,
                           "rule": "argmax val success at depth 4 over {GRPO, RLTT}; tie within 95% CI -> higher val "
                                   "success at depths 1-2; neither > ouro_sft -> ouro_sft + labels v1 (G4)",
                           "per_env": {}}
    for env in args.env:
        cands = [load_candidate(outputs, m, env, args.seed) for m in METHODS]
        rec["per_env"][env] = choose(cands, results, env)
    out = Path(args.out) if args.out else results / "best_ouro.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2))
    for env, r in rec["per_env"].items():
        print(f"{env}: {r['status']} best={r.get('best')} sft={r.get('sft_val_success')} notes={r['notes']}")
    print("wrote", out)
    return rec


if __name__ == "__main__":
    main()
