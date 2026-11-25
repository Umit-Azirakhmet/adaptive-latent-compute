#!/usr/bin/env python3
"""Re-play the fixed Sokoban val boards greedily and keep every episode (inference only, no training).

The trainer logs only val averages. This script repeats exactly the trainer's greedy validation (same boards, same
batched rollout code and settings, read from the run's own ``config.json``) for the SFT start (fresh LoRA, B = 0) and the
final RL adapter of each run, and writes one JSON line per episode, so that boards can be compared before / after
training. The totals are checked against ``val_log.jsonl`` (step 0 and the last step).

    python experiments/rq2_2_ouro_grpo_rltt/scripts/val_trajectories.py   # -> <outputs>/rq2_2_ouro_grpo_rltt/val_trajectories/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.paths import get_paths, rl_checkpoint_root  # noqa: E402
from alc.rl.config import GRPOConfig  # noqa: E402

STUDY = "rq2_2_ouro_grpo_rltt"
# label -> (run whose config is used, adapter run id or None = SFT start, which val_log row it must reproduce)
MODELS: Dict[str, Tuple[str, Optional[str], int]] = {
    "ouro_sft": ("rq22_ouro_grpo_sokoban_curriculum_s0", None, 0),
    "ouro_grpo": ("rq22_ouro_grpo_sokoban_curriculum_s0", "rq22_ouro_grpo_sokoban_curriculum_s0", -1),
    "ouro_rltt": ("rq22_ouro_rltt_sokoban_curriculum_s0", "rq22_ouro_rltt_sokoban_curriculum_s0", -1),
    "qwen_sft": ("rq21_qwen_grpo_sokoban_curriculum_s0", None, 0),
    "qwen_grpo": ("rq21_qwen_grpo_sokoban_curriculum_s0", "rq21_qwen_grpo_sokoban_curriculum_s0", -1),
}


def run_dir(run_id: str, outputs: Path) -> Path:
    return outputs / ("rq2_1_qwen_grpo" if run_id.startswith("rq21") else STUDY) / run_id


def load_run_config(d: Path) -> GRPOConfig:
    return GRPOConfig(**json.loads((d / "config.json").read_text()))


def logged_val(d: Path, row: int) -> Dict[str, Any]:
    return [json.loads(l) for l in (d / "val_log.jsonl").read_text().splitlines() if l.strip()][row]


def record(ep: Any) -> Dict[str, Any]:
    """Compact view of one greedy episode (the board itself is rebuilt from seed + difficulty)."""
    m = ep.meta
    return {"instance_id": ep.instance_id, "seed": m["seed"], "difficulty": m["difficulty"], "max_turns": m["max_turns"],
            "optimal_len": m.get("optimal_len"), "success": bool(ep.success), "reward": ep.reward,
            "actions": [t.action_text for t in ep.turns], "correct": [bool(t.info.get("correct")) for t in ep.turns],
            "effective": [bool(t.info.get("action_is_effective")) for t in ep.turns],
            "valid": [bool(t.info.get("valid")) for t in ep.turns],
            "turn_types": [t.info.get("turn_type") for t in ep.turns],
            "dist": [t.info.get("dist_before") for t in ep.turns] + [ep.turns[-1].info.get("dist_after")]}


def compare(recs: List[Dict[str, Any]], logged: Dict[str, Any]) -> Dict[str, Any]:
    n = sum(r["success"] for r in recs)
    want = round(logged["success_rate"] * logged["episodes"])
    return {"episodes": len(recs), "solved": n, "logged_solved": want, "match": n == want and len(recs) == logged["episodes"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    a = ap.parse_args(argv)
    import torch

    from alc.rl.policy_setup import build_rl_policy, load_rl_weights
    from alc.rl.rewards import make_reward_fn
    from alc.rl.rollout import EnvPool, collect_episodes, make_env_factory
    from alc.rl.trainer import val_instances

    p = get_paths()
    out = p.outputs / STUDY / "val_trajectories"
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    policy, fam = None, None
    for name in a.models:
        run, adapter, row = MODELS[name]
        d = run_dir(run, p.outputs)
        cfg = load_run_config(d)
        if policy is None or fam != cfg.init_policy or adapter is None:  # SFT needs an untouched (B = 0) LoRA
            policy = None
            torch.cuda.empty_cache()
            policy, fam = build_rl_policy(cfg), cfg.init_policy
        if adapter:
            load_rl_weights(policy, rl_checkpoint_root(cfg.ckpt_root, p) / adapter)
        policy.model.eval()
        t0 = time.time()
        b = cfg.batched_generation
        eps = collect_episodes(policy, EnvPool(make_env_factory(cfg.env)), val_instances(cfg.env, cfg.val),
                               reward_fn=make_reward_fn(cfg.env, cfg.rewards), temperature=cfg.temperature, top_p=cfg.top_p,
                               top_k=cfg.top_k, greedy=True, depth=cfg.depth if policy.supports_depth else None,
                               batch_size=cfg.rollout_batch_size, batched=(policy.family != "ouro") if b == "auto" else bool(b),
                               max_turns=cfg.max_turns, max_new_tokens=cfg.max_new_tokens, max_batch_tokens=cfg.rollout_batch_tokens)
        recs = [record(e) for e in eps]
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
        report[name] = {**compare(recs, logged_val(d, row)), "seconds": round(time.time() - t0, 1)}
        print(name, report[name], flush=True)
        old = json.loads((out / "check.json").read_text()) if (out / "check.json").exists() else {}
        (out / "check.json").write_text(json.dumps({**old, **report}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
