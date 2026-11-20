#!/usr/bin/env python3
"""Evaluate Ouro on RAGEN Sokoban episodes at fixed recurrent depth."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alc.jsonlog.jsonl_logger import JSONLLogger
from alc.ouro.inference import GenerationConfig, OuroEngine
from alc.sokoban.rollout import run_sokoban_episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "eval_sokoban.yaml"))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = args.device or cfg.get("device")
    depths = [int(d) for d in (cfg.get("depths") or [cfg.get("depth", 2)])]
    engine = OuroEngine(model_id=cfg.get("model_id"), depth=depths[0], device=device)
    gen = GenerationConfig(**cfg.get("generation", {}))
    env_cfg = dict(cfg.get("env", {}))
    if "dim_room" in env_cfg:
        env_cfg["dim_room"] = tuple(env_cfg["dim_room"])

    out_path = cfg.get("output_jsonl", "outputs/eval/sokoban.jsonl")
    episodes = []
    with JSONLLogger(out_path) as logger:
      for depth in depths:
        engine.set_depth(depth)
        for seed in cfg.get("seeds", [15, 22, 40, 46, 1, 6, 3, 4]):
            ep = run_sokoban_episode(
                engine,
                seed=int(seed),
                max_turn=int(cfg.get("max_turn", 5)),
                max_actions_per_traj=int(cfg.get("max_actions_per_traj", 10)),
                max_actions_per_turn=int(cfg.get("max_actions_per_turn", 2)),
                enable_think=bool(cfg.get("enable_think", False)),
                use_answer_prefill=bool(cfg.get("use_answer_prefill", True)),
                gen_config=gen,
                logger=logger,
                env_kwargs=env_cfg,
            )
            episodes.append(
                {
                    "sample_id": ep.sample_id,
                    "seed": ep.seed,
                    "success": ep.success,
                    "total_reward": ep.total_reward,
                    "turns": ep.turns,
                    "num_actions": ep.num_actions,
                    "valid_action_turns": ep.valid_action_turns,
                    "total_latency_s": ep.total_latency_s,
                    "total_flops_estimate": ep.total_flops_estimate,
                    "depth": depth,
                }
            )

    by_depth = {}
    for d in depths:
        eps = [e for e in episodes if e["depth"] == d]
        by_depth[d] = {"n": len(eps), "success_rate": sum(e["success"] for e in eps) / max(1, len(eps))}
    n = max(1, len(episodes))
    turns = sum(e["turns"] for e in episodes)
    valid_turns = sum(e["valid_action_turns"] for e in episodes)
    summary = {
        "n": len(episodes),
        "success_rate": sum(e["success"] for e in episodes) / n,
        "valid_action_rate": valid_turns / max(1, turns),
        "mean_steps": sum(e["num_actions"] for e in episodes) / n,
        "mean_latency_s": sum(e["total_latency_s"] for e in episodes) / n,
        "mean_flops_estimate": sum(e["total_flops_estimate"] for e in episodes) / n,
        "mean_reward": sum(e["total_reward"] for e in episodes) / n,
        "by_depth": by_depth,
        "episodes": episodes,
        "metric_family": "ragen_sokoban",
    }
    summary_path = Path(out_path).with_suffix(".summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
