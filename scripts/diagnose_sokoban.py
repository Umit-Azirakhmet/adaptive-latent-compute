#!/usr/bin/env python3
"""Diagnose RAGEN Sokoban integration with real Ouro-1.4B.

Verifies env/success scoring via oracle BFS, then runs fixed easy seeds at
depths 1–4 with identical instances. Writes docs-ready JSON under outputs/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alc.jsonlog.jsonl_logger import JSONLLogger
from alc.ouro.inference import GenerationConfig, OuroEngine
from alc.sokoban.ragen_import import load_sokoban_classes
from alc.sokoban.rollout import make_env, run_sokoban_episode

ACTION = {1: "Up", 2: "Down", 3: "Left", 4: "Right"}

# Easy, reproducible 1–2 step puzzles (BFS-verified).
DEFAULT_SEEDS = [15, 22, 40, 46, 1, 6]


def oracle_check(seeds: List[int], env_kwargs: Dict[str, Any]) -> List[Dict[str, Any]]:
    load_sokoban_classes()
    import sys as _sys

    utils = _sys.modules["ragen.env.sokoban.utils"]
    get_path = utils.get_shortest_action_path
    rows = []
    for seed in seeds:
        env = make_env(**env_kwargs)
        obs = env.reset(seed=seed)
        path = get_path(env.room_fixed, env.room_state, MAX_DEPTH=40)
        env2 = make_env(**env_kwargs)
        assert env2.reset(seed=seed) == obs
        success = False
        info: Dict[str, Any] = {}
        for a in path:
            _, _, _, info = env2.step(a)
            if info.get("success"):
                success = True
                break
        rows.append(
            {
                "seed": seed,
                "obs": obs,
                "bfs_len": len(path),
                "bfs_actions": [ACTION[a] for a in path],
                "oracle_success": success,
                "final_info": info,
                "boxes_on_target": int(env2.boxes_on_target),
                "num_boxes": int(env2.num_boxes),
            }
        )
        env.close()
        env2.close()
    return rows


def summarize_episodes(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(episodes))
    turns = sum(e["turns"] for e in episodes)
    valid_turns = sum(e["valid_action_turns"] for e in episodes)
    return {
        "n": len(episodes),
        "success_rate": sum(1 for e in episodes if e["success"]) / n,
        "valid_action_rate": valid_turns / max(1, turns),
        "mean_steps": sum(e["num_actions"] for e in episodes) / n,
        "mean_turns": sum(e["turns"] for e in episodes) / n,
        "mean_latency_s": sum(e["total_latency_s"] for e in episodes) / n,
        "mean_flops_estimate": sum(e["total_flops_estimate"] for e in episodes) / n,
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--model-id", default=None)  # None -> paths.yaml base_models.ouro
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--depths", default="1,2,3,4")
    parser.add_argument("--max-turn", type=int, default=5)
    parser.add_argument("--max-actions-per-traj", type=int, default=10)
    parser.add_argument("--max-actions-per-turn", type=int, default=1)
    parser.add_argument("--enable-think", action="store_true")
    parser.add_argument("--no-prefill", action="store_true")
    parser.add_argument(
        "--out",
        default=str(ROOT / "outputs" / "smoke" / "sokoban_diagnosis.json"),
    )
    args = parser.parse_args()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    depths = [int(x) for x in args.depths.split(",") if x.strip()]
    env_kwargs = {
        "dim_room": (6, 6),
        "num_boxes": 1,
        "max_steps": 100,
        "search_depth": 10,
        "observation_format": "grid",
    }

    print("=== Oracle env/success check ===", flush=True)
    oracle = oracle_check(seeds, env_kwargs)
    for row in oracle:
        print(
            f"seed={row['seed']} bfs_len={row['bfs_len']} "
            f"oracle_success={row['oracle_success']} acts={row['bfs_actions']}",
            flush=True,
        )
        print(row["obs"], flush=True)
    assert all(r["oracle_success"] for r in oracle), "Oracle failed — env/scoring bug"

    print("=== Loading Ouro ===", flush=True)
    engine = OuroEngine(model_id=args.model_id, depth=depths[0], device=args.device)
    gen = GenerationConfig(
        max_new_tokens=64,
        do_sample=False,
        temperature=0.0,
        stop_strings=["</answer>"],
    )

    depth_results: Dict[str, Any] = {}
    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    for d in depths:
        print(f"=== Depth {d} ===", flush=True)
        engine.set_depth(d)
        jsonl_path = out_dir / f"sokoban_diag_depth{d}.jsonl"
        episodes = []
        with JSONLLogger(str(jsonl_path)) as logger:
            for seed in seeds:
                ep = run_sokoban_episode(
                    engine,
                    seed=seed,
                    max_turn=args.max_turn,
                    max_actions_per_traj=args.max_actions_per_traj,
                    max_actions_per_turn=args.max_actions_per_turn,
                    enable_think=bool(args.enable_think),
                    use_answer_prefill=not args.no_prefill,
                    gen_config=gen,
                    logger=logger,
                    env_kwargs=env_kwargs,
                )
                traj = []
                for h in ep.history:
                    traj.append(
                        {
                            "obs_before": h["obs_before"],
                            "action_names": h["action_names"],
                            "raw": h["llm_raw"][:200],
                            "reward": h["reward"],
                            "success": h["success"],
                            "info": h["info"],
                        }
                    )
                row = {
                    "sample_id": ep.sample_id,
                    "seed": ep.seed,
                    "success": ep.success,
                    "total_reward": ep.total_reward,
                    "turns": ep.turns,
                    "num_actions": ep.num_actions,
                    "valid_action_turns": ep.valid_action_turns,
                    "total_latency_s": ep.total_latency_s,
                    "total_flops_estimate": ep.total_flops_estimate,
                    "trajectory": traj,
                    "oracle": next(r for r in oracle if r["seed"] == seed),
                }
                episodes.append(row)
                print(
                    f"  seed={seed} success={ep.success} steps={ep.num_actions} "
                    f"valid_turns={ep.valid_action_turns}/{ep.turns} "
                    f"acts={[h['action_names'] for h in ep.history]}",
                    flush=True,
                )
        depth_results[str(d)] = summarize_episodes(episodes)

    report = {
        "model_id": args.model_id,
        "device": args.device,
        "seeds": seeds,
        "depths": depths,
        "enable_think": bool(args.enable_think),
        "use_answer_prefill": not args.no_prefill,
        "max_actions_per_turn": args.max_actions_per_turn,
        "env": env_kwargs,
        "oracle": oracle,
        "by_depth": depth_results,
        "integration_notes": {
            "env_scoring": "oracle BFS reaches info['success']=True on all listed seeds",
            "benchmark_rules": "unchanged: SimpleSokoban 6x6/1-box, RAGEN success flag, || actions",
        },
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: depth_results[k] for k in depth_results}, indent=2)[:4000])
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
