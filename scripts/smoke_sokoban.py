#!/usr/bin/env python3
"""Smoke-test RAGEN Sokoban rollouts with Ouro at fixed depth."""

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
    parser.add_argument("--config", default=str(ROOT / "configs" / "smoke_sokoban.yaml"))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = args.device or cfg.get("device", "cuda:2")
    engine = OuroEngine(model_id=cfg["model_id"], depth=int(cfg["depth"]), device=device)
    gen = GenerationConfig(**cfg.get("generation", {}))
    env_cfg = dict(cfg.get("env", {}))
    if "dim_room" in env_cfg:
        env_cfg["dim_room"] = tuple(env_cfg["dim_room"])

    out_path = cfg.get("output_jsonl", "outputs/smoke/sokoban.jsonl")
    episodes = []
    with JSONLLogger(out_path) as logger:
        for seed in cfg.get("seeds", [0, 1, 2]):
            ep = run_sokoban_episode(
                engine,
                seed=int(seed),
                max_turn=int(cfg.get("max_turn", 5)),
                max_actions_per_traj=int(cfg.get("max_actions_per_traj", 10)),
                enable_think=bool(cfg.get("enable_think", True)),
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
                    "metric_family": ep.metric_family,
                }
            )

    success_rate = sum(1 for e in episodes if e["success"]) / max(1, len(episodes))
    summary = {
        "n": len(episodes),
        "success_rate": success_rate,
        "episodes": episodes,
        "output_jsonl": out_path,
        "note": "success uses RAGEN SokobanEnv info['success'] (boxes_on_target == num_boxes).",
    }
    summary_path = Path(out_path).with_suffix(".summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
