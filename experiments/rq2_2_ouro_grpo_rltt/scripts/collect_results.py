#!/usr/bin/env python3
"""Raw RQ2.2 logs (outputs/) → small committed CSVs (results/). Copied from RQ2.1's collector and extended.

    python experiments/rq2_2_ouro_grpo_rltt/scripts/collect_results.py

* ``train_curves.csv``       one row per (run, step): train + update metrics, val metrics where run
* ``per_loop_curves.csv``    long format: run, method, env, seed, step, source (val|update), metric, loop, value
* ``stability_summary.csv``  Table B: reward variance, entropy trend, grad-norm spikes, KL, zero-var, echo-trap
* ``compute_used.csv``       steps, episodes (rollout budget), tokens, FLOPs, GPU-hours
* ``depth_after_rl.csv``     Table C: Eval A test success at d=1..4 + gate, from ``results/eval_test/<label>/``
* ``runs/<run_id>/{config,summary}.json``

Smoke runs (``*_smoke``) and full-step timing runs (``*_fullstep``) are never collected.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.paths import get_paths  # noqa: E402

STUDY = "rq2_2_ouro_grpo_rltt"
RESULTS = ROOT / "experiments" / STUDY / "results"
LOOP_RE = re.compile(r"^(?:loop|update)/(.+)_loop(\d+)$")


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys: List[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def method_of(cfg: Dict[str, Any]) -> str:
    """grpo | rltt (= exit_pdf weights, the main RLTT run) | rltt_uniform | rltt_linear | rltt_explicit"""
    if cfg.get("loss") != "rltt":
        return str(cfg.get("loss"))
    w = (cfg.get("loss_kwargs") or {}).get("weights", "exit_pdf")
    return "rltt" if w == "exit_pdf" else f"rltt_{w if isinstance(w, str) else 'explicit'}"


def episodes_to_frac(val: List[Dict[str, Any]], frac: float = 0.9) -> Optional[int]:
    """Episodes until val success first reaches SFT + frac·(final − SFT). None when the run did not
    improve over SFT ("90% of final" is undefined then)."""
    if not val:
        return None
    s0, final = val[0].get("success_rate", 0.0), val[-1].get("success_rate", 0.0)
    if final <= s0:
        return None
    for r in val:
        if r.get("success_rate", 0.0) >= s0 + frac * (final - s0):
            return int(r.get("episodes_seen", 0))
    return None


def mean_or_none(xs: List[float]) -> Optional[float]:
    return statistics.fmean(xs) if xs else None


def per_loop_rows(base: Dict[str, Any], rec: Dict[str, Any], source: str) -> List[Dict[str, Any]]:
    out = []
    for k, v in rec.items():
        m = LOOP_RE.match(k)
        if m and (k.startswith("loop/") == (source == "val")) and isinstance(v, (int, float)):
            out.append({**base, "step": rec["step"], "episodes_seen": rec.get("episodes_seen"), "source": source,
                        "metric": m.group(1), "loop": int(m.group(2)), "value": v})
    return out


def collect_runs(root: Path, dst_runs: Optional[Path] = None):
    curves, loops, stab, compute = [], [], [], []
    for run_dir in sorted(p for p in root.glob("rq22_*") if p.is_dir()):
        rid = run_dir.name
        if rid.endswith(("_smoke", "_fullstep")) or not (run_dir / "config.json").exists():
            continue
        cfg = json.loads((run_dir / "config.json").read_text())
        train, val = read_jsonl(run_dir / "train_log.jsonl"), read_jsonl(run_dir / "val_log.jsonl")
        if not train:
            continue
        base = {"run_id": rid, "method": method_of(cfg), "env": cfg.get("env"), "seed": cfg.get("seed")}
        vby = {int(v["step"]): v for v in val}
        valcols = lambda v: {f"val/{k}": x for k, x in v.items() if k not in ("step", "episodes_seen")}  # noqa: E731
        if 0 in vby:
            curves.append({**base, "step": 0, "episodes_seen": 0, **valcols(vby[0])})
        for r in train:
            curves.append({**base, **r, **(valcols(vby[int(r["step"])]) if int(r["step"]) in vby else {})})
            loops += per_loop_rows(base, r, "update")
        for v in val:
            loops += per_loop_rows(base, v, "val")
        g = lambda k: [float(r[k]) for r in train if r.get(k) is not None]  # noqa: E731
        ent, gn = g("update/entropy"), g("update/grad_norm")
        q = max(1, len(ent) // 10)
        med = statistics.median(gn) if gn else None
        summ = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
        stab.append({
            **base, "steps": len(train), "finished": bool(summ),
            "reward_mean_first10": mean_or_none(g("train/reward_mean")[:10]),
            "reward_mean_last10": mean_or_none(g("train/reward_mean")[-10:]),
            "reward_var_mean": mean_or_none(g("train/reward_var")),
            "entropy_first10pct": mean_or_none(ent[:q]), "entropy_last10pct": mean_or_none(ent[-q:]),
            "grad_norm_median": med, "grad_norm_max": max(gn) if gn else None,
            "grad_norm_spikes_gt5x_median": sum(x > 5 * med for x in gn) if gn else None,
            "kl_last10_mean": mean_or_none(g("update/kl")[-10:]),
            "zero_var_frac_mean": mean_or_none(g("grpo/zero_var_frac")),
            "echo_trap_rate_mean": mean_or_none(g("train/echo_trap_rate")),
            "val_success_sft": vby[0].get("success_rate") if 0 in vby else None,
            "val_success_final": val[-1].get("success_rate") if val else None,
            "episodes_to_90pct_final": episodes_to_frac(val) if summ else None,
        })
        tot = lambda k: sum(r.get(k, 0) * r.get("train/episodes", 0) for r in train)  # noqa: E731
        compute.append({
            **base, "gpu": summ.get("gpu"), "steps": len(train), "episodes": train[-1].get("episodes_seen"),
            "B": cfg.get("tasks_per_step"), "G": cfg.get("group_size"),
            "tokens_gen": tot("train/tokens_gen_mean"), "tokens_prefill": tot("train/tokens_prefill_mean"),
            "rollout_flops": tot("train/flops_mean"),
            "rollout_h": sum(r.get("rollout_s", 0) for r in train) / 3600,
            "update_h": sum(r.get("update_s", 0) for r in train) / 3600,
            "val_h": sum(v.get("val_time_s", 0) + v.get("loop/readout_s", 0) for v in val) / 3600,
            # summed per step + val: summary.wall_clock_h restarts at 0 when a run is resumed
            "gpu_hours": (sum(r.get("step_s", 0) for r in train)
                          + sum(v.get("val_time_s", 0) + v.get("loop/readout_s", 0) for v in val)) / 3600,
            "peak_mem_gb": max(r.get("gpu_mem_peak_gb", 0) for r in train),
        })
        if dst_runs is not None:
            (dst_runs / rid).mkdir(parents=True, exist_ok=True)
            for f in ("config.json", "summary.json"):
                if (run_dir / f).exists():
                    shutil.copy(run_dir / f, dst_runs / rid / f)
    return curves, loops, stab, compute


def depth_after_rl(eval_root: Path) -> List[Dict[str, Any]]:
    """Eval A summaries of every checkpoint label, tagged with the label (the RQ1 condition names
    are the same for every checkpoint)."""
    rows: List[Dict[str, Any]] = []
    for d in sorted(p for p in eval_root.glob("*") if (p / "episode_summary.csv").exists()):
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        with open(d / "episode_summary.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({"label": d.name, "policy": meta.get("policy"), **r})
    return rows


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    curves, loops, stab, compute = collect_runs(get_paths().outputs / STUDY, RESULTS / "runs")
    depth = depth_after_rl(RESULTS / "eval_test")
    for name, rows in (("train_curves", curves), ("per_loop_curves", loops), ("stability_summary", stab),
                       ("compute_used", compute), ("depth_after_rl", depth)):
        write_csv(RESULTS / f"{name}.csv", rows)
    print(f"runs: {len(stab)}; curve rows: {len(curves)}; per-loop rows: {len(loops)}; depth rows: {len(depth)}")


if __name__ == "__main__":
    main()
