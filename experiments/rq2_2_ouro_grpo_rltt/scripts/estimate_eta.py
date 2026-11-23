#!/usr/bin/env python3
"""RQ2.2 pre-run time estimate from measured smoke / batching numbers (no GPU, no model).

Sokoban is calibrated on the measured full-size step (128 easy episodes) and its 300-episode validation; medium and
hard, and everything for NESTful (only 8-episode smokes), remain **extrapolations**. Inputs:

* Sokoban (if ``*_fullstep`` logs exist): update cost per token, rollout cost per turn, share of episodes kept, val time,
  and the probe time <- the full-size step. Otherwise and for NESTful:
* update cost per token      <- smoke ``train_log.jsonl`` (update_s minus probe_s) / tokens in the kept episodes
* rollout cost per turn      <- ``batched_generation_check.json`` (bf16, 32k batch tokens)
* val + readout cost per turn<- smoke ``val_log.jsonl`` (step 0)
* turns, tokens per episode  <- RQ1's committed Eval A sweep of ouro_sft at d=4 (greedy, test)
* task mix, val set          <- the run configs and the frozen splits

    python experiments/rq2_2_ouro_grpo_rltt/scripts/estimate_eta.py  # writes results/eta_estimate.json
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

STUDY = "rq2_2_ouro_grpo_rltt"
RES = ROOT / "experiments" / STUDY / "results"
PROBE_EVERY = 5


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def episode_stats(rq1_csv: Path) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """env -> difficulty -> (turns, prompt+generated tokens) per episode for ouro_sft d=4."""
    out: Dict[str, Dict[str, Tuple[float, float]]] = {}
    with open(rq1_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["condition"] == "ouro_d4" and r["env"] in ("sokoban", "nestful") and r["split"] == "test" \
                    and r["difficulty"] != "all" and r["mean_turns"]:
                out.setdefault(r["env"], {})[r["difficulty"]] = (
                    float(r["mean_turns"]), float(r["mean_tokens_prefill"]) + float(r["mean_tokens_gen"]))
    return out


def phase_mixes(env: str, curriculum: Dict[str, Any], natural: Dict[str, float]) -> List[Tuple[float, Dict[str, float]]]:
    """[(fraction of steps, {difficulty: probability})]"""
    out, prev = [], 0.0
    for p in curriculum["phases"]:
        mix = natural if p["mix"] == "natural" else {str(k): float(v) for k, v in p["mix"].items()}
        out.append((float(p["until"]) - prev, mix))
        prev = float(p["until"])
    return out


def step_seconds(episodes: int, turns: float, tokens: float, s_turn: float, s_token: float, keep: float,
                 probe_s: float) -> Dict[str, float]:
    """One training step. ``keep`` = fraction of episodes surviving the zero-variance drop (update only)."""
    roll = episodes * turns * s_turn
    upd = episodes * tokens * s_token * keep
    return {"rollout_s": roll, "update_s": upd, "probe_s": probe_s, "total_s": roll + upd + probe_s}


def measured(env: str, outputs: Path, check: Dict[str, Any]) -> Dict[str, float]:
    pat = f"rq22_ouro_grpo_{env}_curriculum_s0_smoke"
    tr = read_jsonl(outputs / STUDY / pat / "train_log.jsonl")[0]
    val = read_jsonl(outputs / STUDY / pat / "val_log.jsonl")[0]
    per_ep = tr["train/tokens_prefill_mean"] + tr["train/tokens_gen_mean"]
    kept_tokens = tr["grpo/episodes_kept"] * per_ep
    chk = next(r for r in check["results"] if r["env"] == env)
    return {"s_token": tr["update_s"] / kept_tokens, "s_turn_batched": chk["time_batched_s"] / chk["states"],
            "s_turn_sequential": chk["time_sequential_s"] / chk["states"],
            "s_val_turn": (val["val_time_s"] + val["loop/readout_s"]) / val["loop/turns"],
            "s_val_turn_rollout": val["val_time_s"] / val["loop/turns"],
            "s_readout_turn": val["loop/readout_s"] / val["loop/turns"]}


def full_step(env: str, outputs: Path) -> Dict[str, float]:
    """Costs measured on the full-size step + full validation of ``env``; empty if it was not run."""
    d = outputs / STUDY / f"rq22_ouro_grpo_{env}_s0_fullstep"
    if not (d / "val_log.jsonl").exists():
        return {}
    tr, val = read_jsonl(d / "train_log.jsonl")[0], read_jsonl(d / "val_log.jsonl")[0]
    n = tr["train/episodes"]
    kept_tokens = tr["grpo/episodes_kept"] * (tr["train/tokens_prefill_mean"] + tr["train/tokens_gen_mean"])
    return {"s_token": tr["update_s"] / kept_tokens, "s_turn_batched": tr["rollout_s"] / (n * tr["train/turns_mean"]),
            "keep_low": tr["grpo/episodes_kept"] / n, "val_rollout_s": val["val_time_s"], "val_readout_s": val["loop/readout_s"]}


def probe_seconds(env: str, outputs: Path) -> float:
    """Seconds of one RLTT gradient probe (one micro-batch; runs every ``PROBE_EVERY`` steps)."""
    for rid in (f"rq22_ouro_rltt_{env}_s0_fullstep", f"rq22_ouro_rltt_{env}_curriculum_s0_smoke"):
        p = outputs / STUDY / rid / "train_log.jsonl"
        if p.exists():
            return read_jsonl(p)[0]["update/probe_s"]
    raise FileNotFoundError(f"no RLTT log for {env}")


def rltt_overheads(outputs: Path) -> Dict[str, float]:
    """RLTT minus GRPO update time (probe excluded) and the probe's cost per probed token."""
    g = read_jsonl(outputs / STUDY / "rq22_ouro_grpo_sokoban_curriculum_s0_smoke/train_log.jsonl")[0]
    r = read_jsonl(outputs / STUDY / "rq22_ouro_rltt_sokoban_curriculum_s0_smoke/train_log.jsonl")[0]
    tok = r["train/tokens_prefill_mean"] + r["train/tokens_gen_mean"]
    tokens_per_turn = tok / r["train/turns_mean"]
    probe_turns = r["update/probe_tokens"] / (r["train/tokens_gen_mean"] / r["train/turns_mean"])
    return {"update_s_grpo": g["update_s"], "update_s_rltt_without_probe": r["update_s"] - r["update/probe_s"],
            "probe_s": r["update/probe_s"],
            "probe_s_per_token": r["update/probe_s"] / (probe_turns * tokens_per_turn)}


def estimate(env: str, cfg: Any, stats: Dict[str, Tuple[float, float]], natural: Dict[str, float],
             m: Dict[str, float], probe_s: float, val_counts: Dict[str, int]) -> Dict[str, Any]:
    n = cfg.episodes_per_step
    probe = probe_s / PROBE_EVERY  # charged to every run (GRPO does not pay it; < 1 % of a run)
    keep_low = m.get("keep_low", 0.5)
    phases, tot = [], {"low_h": 0.0, "high_h": 0.0, "seq_high_h": 0.0}
    for frac, mix in phase_mixes(env, cfg.curriculum, natural):
        turns = sum(p * stats[d][0] for d, p in mix.items())
        toks = sum(p * stats[d][1] for d, p in mix.items())
        steps = frac * cfg.steps
        hi = step_seconds(n, turns, toks, m["s_turn_batched"], m["s_token"], 1.0, probe)
        lo = step_seconds(n, turns, toks, m["s_turn_batched"], m["s_token"], keep_low, probe)
        sq = step_seconds(n, turns, toks, m["s_turn_sequential"], m["s_token"], 1.0, probe)
        phases.append({"steps": steps, "mix": mix, "turns_per_episode": turns, "tokens_per_episode": toks,
                       "rollout_s": hi["rollout_s"], "update_s_high": hi["update_s"], "update_s_low": lo["update_s"],
                       "probe_s_avg": probe, "step_s_low": lo["total_s"], "step_s_high": hi["total_s"],
                       "step_s_sequential_high": sq["total_s"]})
        for k, v in (("low_h", lo), ("high_h", hi), ("seq_high_h", sq)):
            tot[k] += steps * v["total_s"] / 3600
    n_val = cfg.steps // cfg.val_every + (1 if cfg.val_at_start else 0)
    val_s = sum(c * stats[d][0] for d, c in val_counts.items()) * m["s_val_turn"]
    val_rollout_s = sum(c * stats[d][0] for d, c in val_counts.items()) * m["s_val_turn_rollout"]
    if "val_rollout_s" in m:  # measured on the whole val set
        val_rollout_s, val_s = m["val_rollout_s"], m["val_rollout_s"] + m["val_readout_s"]
    val_h = n_val * val_s / 3600
    return {"env": env, "phases": phases, "val_episodes": sum(val_counts.values()), "n_val": n_val, "val_s_each": val_s,
            "val_rollout_s_each": val_rollout_s, "val_readout_s_each": val_s - val_rollout_s, "val_h_total": val_h,
            "train_h_low": tot["low_h"], "train_h_high": tot["high_h"], "train_h_sequential_high": tot["seq_high_h"],
            "run_h_low": tot["low_h"] + val_h, "run_h_high": tot["high_h"] + val_h, "measured": m, "keep_low": keep_low,
            "calibrated_on_full_step": "val_rollout_s" in m}


def main() -> Dict[str, Any]:
    from collections import Counter

    from alc.paths import get_paths
    from alc.rl.config import load_config
    from alc.rl.trainer import val_instances
    from alc.splits import nestful_ids

    out_root = get_paths().outputs
    check = json.loads((RES / "batched_generation_check.json").read_text())
    stats = episode_stats(ROOT / "experiments/rq1_depth_sweep/results/episode_summary.csv")
    ids = {d: len(nestful_ids("train", d)) for d in ("2", "3", "4+")}
    natural = {d: c / sum(ids.values()) for d, c in ids.items()}
    ov = rltt_overheads(out_root)
    res: Dict[str, Any] = {"assumptions": __doc__, "nestful_train_mix": natural, "rltt_overheads": ov, "envs": {}}
    for env in ("sokoban", "nestful"):
        cfg = load_config(f"experiments/{STUDY}/configs/grpo_{env}.yaml")
        val = Counter(d for _, d in val_instances(env, cfg.val))
        res["envs"][env] = estimate(env, cfg, stats[env], natural, {**measured(env, out_root, check), **full_step(env, out_root)},
                                    probe_seconds(env, out_root), dict(val))
        res["envs"][env]["episode_stats"] = stats[env]
    (RES / "eta_estimate.json").write_text(json.dumps(res, indent=1))
    for env, e in res["envs"].items():
        print(env, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in e.items()
                    if k not in ("phases", "measured", "episode_stats")})
        for p in e["phases"]:
            print("  ", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in p.items()})
        print("   measured", {k: round(v, 5) for k, v in e["measured"].items()})
    print("rltt", {k: round(v, 4) for k, v in ov.items()}, "nestful mix", {k: round(v, 3) for k, v in natural.items()}, ids)
    return res


if __name__ == "__main__":
    main()
