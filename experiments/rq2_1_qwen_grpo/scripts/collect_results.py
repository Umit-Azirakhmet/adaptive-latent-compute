#!/usr/bin/env python3
"""Raw training logs (outputs/) → small committed CSVs (results/), RQ2.1 §8.

    python experiments/rq2_1_qwen_grpo/scripts/collect_results.py

* ``results/train_curves.csv``     one row per (run, step): train + update metrics, val metrics where run
* ``results/stability_summary.csv`` one row per run: reward var, entropy trend, grad-norm spikes, KL,
                                    zero-var groups, echo-trap, episodes to 90% of final val success
* ``results/compute_used.csv``      one row per run: steps, episodes (rollout budget), tokens, FLOPs, GPU-hours
* ``results/test_summary.csv``      copied from ``results/eval/episode_summary.csv`` (Eval A, via RQ1 harness)
* ``results/runs/<run_id>/{config,summary}.json``
"""

from __future__ import annotations

import csv
import json
import shutil
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.paths import get_paths  # noqa: E402

STUDY = "rq2_1_qwen_grpo"
RESULTS = ROOT / "experiments" / STUDY / "results"


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys: List[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def episodes_to_frac(val: List[Dict[str, Any]], frac: float = 0.9) -> Optional[int]:
    if not val:
        return None
    s0 = val[0].get("success_rate", 0.0)
    final = val[-1].get("success_rate", 0.0)
    target = s0 + frac * (final - s0) if final > s0 else frac * final
    for r in val:
        if r.get("success_rate", 0.0) >= target:
            return int(r.get("episodes_seen", 0))
    return None


def main() -> None:
    root = get_paths().outputs / STUDY
    RESULTS.mkdir(parents=True, exist_ok=True)
    curves, stab, compute = [], [], []
    for run_dir in sorted(p for p in root.glob("rq21_*") if p.is_dir()):
        if run_dir.name.endswith("_smoke"):
            continue
        rid = run_dir.name
        cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
        train = read_jsonl(run_dir / "train_log.jsonl")
        val = read_jsonl(run_dir / "val_log.jsonl")
        if not train:
            continue
        vby = {int(v["step"]): v for v in val}
        for r in train:
            row = {"run_id": rid, "env": cfg.get("env"), "seed": cfg.get("seed"), **r}
            v = vby.get(int(r["step"]))
            if v:
                row.update({f"val/{k}": x for k, x in v.items() if k not in ("step", "episodes_seen")})
            curves.append(row)
        if 0 in vby:  # SFT baseline row (before any update)
            curves.insert(len(curves) - len(train), {"run_id": rid, "env": cfg.get("env"), "seed": cfg.get("seed"),
                                                      "step": 0, "episodes_seen": 0,
                                                      **{f"val/{k}": x for k, x in vby[0].items()
                                                         if k not in ("step", "episodes_seen")}})
        g = lambda k: [float(r[k]) for r in train if r.get(k) is not None]  # noqa: E731
        ent = g("update/entropy")
        gn = g("update/grad_norm")
        q = max(1, len(ent) // 10)
        med_gn = statistics.median(gn) if gn else 0.0
        stab.append({
            "run_id": rid, "env": cfg.get("env"), "seed": cfg.get("seed"), "steps": len(train),
            "reward_mean_first10": statistics.fmean(g("train/reward_mean")[:10]) if train else None,
            "reward_mean_last10": statistics.fmean(g("train/reward_mean")[-10:]) if train else None,
            "reward_var_mean": statistics.fmean(g("train/reward_var")) if train else None,
            "entropy_first10pct": statistics.fmean(ent[:q]) if ent else None,
            "entropy_last10pct": statistics.fmean(ent[-q:]) if ent else None,
            "grad_norm_median": med_gn, "grad_norm_max": max(gn) if gn else None,
            "grad_norm_spikes_gt5x_median": sum(x > 5 * med_gn for x in gn) if gn else 0,
            "kl_last10_mean": statistics.fmean(g("update/kl")[-10:]) if g("update/kl") else None,
            "zero_var_frac_mean": statistics.fmean(g("grpo/zero_var_frac")),
            "echo_trap_rate_mean": statistics.fmean(g("train/echo_trap_rate")),
            "val_success_sft": val[0].get("success_rate") if val else None,
            "val_success_final": val[-1].get("success_rate") if val else None,
            "episodes_to_90pct_final": episodes_to_frac(val),
        })
        summ = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
        compute.append({
            "run_id": rid, "env": cfg.get("env"), "gpu": summ.get("gpu"), "steps": len(train),
            "episodes": train[-1].get("episodes_seen"),
            "B": cfg.get("tasks_per_step"), "G": cfg.get("group_size"),
            "tokens_gen": sum(r.get("train/tokens_gen_mean", 0) * r.get("train/episodes", 0) for r in train),
            "tokens_prefill": sum(r.get("train/tokens_prefill_mean", 0) * r.get("train/episodes", 0) for r in train),
            "rollout_flops": sum(r.get("train/flops_mean", 0) * r.get("train/episodes", 0) for r in train),
            "rollout_h": sum(r.get("rollout_s", 0) for r in train) / 3600,
            "update_h": sum(r.get("update_s", 0) for r in train) / 3600,
            "gpu_hours": summ.get("wall_clock_h") or train[-1].get("elapsed_h"),
            "peak_mem_gb": max(r.get("gpu_mem_peak_gb", 0) for r in train),
        })
        dst = RESULTS / "runs" / rid
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "summary.json"):
            if (run_dir / f).exists():
                shutil.copy(run_dir / f, dst / f)
    write_csv(RESULTS / "train_curves.csv", curves)
    write_csv(RESULTS / "stability_summary.csv", stab)
    write_csv(RESULTS / "compute_used.csv", compute)
    ev = RESULTS / "eval" / "episode_summary.csv"
    if ev.exists():
        shutil.copy(ev, RESULTS / "test_summary.csv")
    print(f"runs: {len(stab)}; curves rows: {len(curves)} -> {RESULTS}")


if __name__ == "__main__":
    main()
