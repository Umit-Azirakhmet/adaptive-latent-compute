#!/usr/bin/env python3
"""Compare constrained vs unconstrained NESTful decoding at depths 1–4.

Sokoban constrained decoding is skipped (valid-action rate already 100% at d≥2).
Runs real Ouro-1.4B inference. Does not change scoring or recurrent-depth logic.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alc.constrained.enforcer import library_info
from alc.jsonlog.jsonl_logger import JSONLLogger
from alc.nestful.format_utils import parse_interactive_object, parse_official_json_list
from alc.nestful.official_eval import (
    load_nestful_samples,
    run_official_inference,
    score_with_official_scorer,
    write_predictions_jsonl,
)
from alc.nestful.interactive import run_interactive_episode
from alc.ouro.inference import GenerationConfig, OuroEngine
from alc.sokoban.rollout import run_sokoban_episode


def _mean(xs: List[float]) -> float:
    return sum(xs) / max(1, len(xs))


def eval_official(
    engine: OuroEngine,
    samples,
    *,
    constrained: bool,
    out_dir: Path,
    tag: str,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / f"official_{tag}.jsonl"
    with JSONLLogger(str(jsonl)) as logger:
        rows = run_official_inference(
            engine, samples, constrained_decoding=constrained, logger=logger
        )
    preds = out_dir / f"official_{tag}_preds.jsonl"
    write_predictions_jsonl(str(preds), rows)
    # Local parse rate (syntax) + official scorer when possible.
    parse_ok = 0
    for r in rows:
        ok, _, _ = parse_official_json_list(r["generated_text"])
        parse_ok += int(ok)
    metrics = None
    try:
        metrics = score_with_official_scorer(rows)
    except Exception as e:
        metrics = {"error": str(e)}
    return {
        "constrained_decoding": constrained,
        "n": len(rows),
        "parse_rate": parse_ok / max(1, len(rows)),
        "mean_latency_s": _mean([float(r["latency_s"]) for r in rows]),
        "mean_generated_tokens": _mean([float(r["generated_tokens"]) for r in rows]),
        "mean_prompt_tokens": _mean([float(r.get("prompt_tokens") or 0) for r in rows]),
        "mean_flops_estimate": _mean(
            [float((r.get("compute") or {}).get("flops_estimate") or 0) for r in rows]
        ),
        "official_metrics": metrics,
        "preds_path": str(preds),
        "samples": [
            {
                "sample_id": r["sample_id"],
                "generated_text": r["generated_text"][:240],
                "parse_ok": parse_official_json_list(r["generated_text"])[0],
                "latency_s": r["latency_s"],
                "generated_tokens": r["generated_tokens"],
            }
            for r in rows
        ],
    }


def eval_interactive(
    engine: OuroEngine,
    samples,
    *,
    constrained: bool,
    max_turns: int = 4,
) -> Dict[str, Any]:
    episodes = []
    turn0_tool = 0
    parse_turns = 0
    total_turns = 0
    latencies: List[float] = []
    tokens: List[float] = []
    flops: List[float] = []
    for sample in samples:
        ep = run_interactive_episode(
            engine,
            sample,
            max_turns=max_turns,
            constrained_decoding=constrained,
        )
        ep_lat = 0.0
        ep_tok = 0.0
        ep_flops = 0.0
        for i, h in enumerate(ep.history):
            total_turns += 1
            kind, _ = parse_interactive_object(
                json.dumps(h["action"]) if isinstance(h["action"], dict) else str(h["action"])
            )
            fb = h.get("feedback") or {}
            if fb.get("status") != "parse_error" and (
                "name" in (h.get("action") or {}) or "final_answer" in (h.get("action") or {})
            ):
                parse_turns += 1
            if i == 0 and (
                kind == "tool_call"
                or (isinstance(h.get("action"), dict) and "name" in h["action"])
            ):
                turn0_tool += 1
            ep_lat += float(h.get("latency_s") or 0.0)
            ep_tok += float(h.get("generated_tokens") or 0.0)
            ep_flops += float(h.get("flops_estimate") or 0.0)
        latencies.append(ep_lat)
        tokens.append(ep_tok)
        flops.append(ep_flops)
        episodes.append(
            {
                "sample_id": ep.sample_id,
                "success": ep.success,
                "turns": ep.turns,
                "tool_calls": ep.tool_calls,
                "premature_finals": ep.premature_finals,
                "actions": [h.get("action") for h in ep.history],
            }
        )
    n = max(1, len(episodes))
    return {
        "constrained_decoding": constrained,
        "n": len(episodes),
        "success_rate": sum(1 for e in episodes if e["success"]) / n,
        "turn0_tool_rate": turn0_tool / n,
        "parse_turn_rate": parse_turns / max(1, total_turns),
        "mean_turns": _mean([float(e["turns"]) for e in episodes]),
        "mean_tool_calls": _mean([float(e["tool_calls"]) for e in episodes]),
        "mean_latency_s": _mean(latencies),
        "mean_generated_tokens": _mean(tokens),
        "mean_flops_estimate": _mean(flops),
        "episodes": episodes,
    }


def eval_sokoban_gate(engine: OuroEngine, seeds: List[int]) -> Dict[str, Any]:
    """Confirm Sokoban valid-action rate; skip CD if already ~100%."""
    episodes = []
    for seed in seeds:
        ep = run_sokoban_episode(
            engine,
            seed=seed,
            max_turn=5,
            max_actions_per_traj=10,
            max_actions_per_turn=1,
            enable_think=False,
            use_answer_prefill=True,
            gen_config=GenerationConfig(
                max_new_tokens=64, do_sample=False, temperature=0.0, stop_strings=["</answer>"]
            ),
        )
        episodes.append(
            {
                "seed": seed,
                "success": ep.success,
                "turns": ep.turns,
                "valid_action_turns": ep.valid_action_turns,
                "num_actions": ep.num_actions,
            }
        )
    turns = sum(e["turns"] for e in episodes)
    valid = sum(e["valid_action_turns"] for e in episodes)
    rate = valid / max(1, turns)
    return {
        "valid_action_rate": rate,
        "success_rate": sum(e["success"] for e in episodes) / max(1, len(episodes)),
        "constrained_decoding_applied": False,
        "reason": (
            "skipped: valid-action rate already >= 0.99; action-token CD not needed"
            if rate >= 0.99
            else "would apply action-token CD (rate < 0.99)"
        ),
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--depths", default="1,2,3,4")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--interactive-max-turns", type=int, default=3)
    parser.add_argument(
        "--out",
        default=str(ROOT / "outputs" / "smoke" / "constrained_compare.json"),
    )
    parser.add_argument("--skip-sokoban", action="store_true")
    parser.add_argument("--official-only", action="store_true")
    args = parser.parse_args()

    depths = [int(x) for x in args.depths.split(",") if x.strip()]
    samples = load_nestful_samples(limit=args.limit)
    out_path = Path(args.out)
    out_dir = out_path.parent / "constrained"
    out_dir.mkdir(parents=True, exist_ok=True)

    from alc.constrained.enforcer import clear_prefix_fn_cache

    clear_prefix_fn_cache()
    print("Library:", library_info(), flush=True)
    print(f"Loading Ouro on {args.device} ...", flush=True)
    engine = OuroEngine(depth=depths[0], device=args.device)

    report: Dict[str, Any] = {
        "library": library_info(),
        "device": args.device,
        "limit": args.limit,
        "depths": depths,
        "by_depth": {},
        "sokoban": None,
    }

    for d in depths:
        print(f"=== Depth {d} ===", flush=True)
        engine.set_depth(d)
        depth_dir = out_dir / f"depth{d}"
        uncon = eval_official(
            engine, samples, constrained=False, out_dir=depth_dir, tag="unconstrained"
        )
        print(
            f"  official unconstrained parse={uncon['parse_rate']:.2f} "
            f"lat={uncon['mean_latency_s']:.2f}s tok={uncon['mean_generated_tokens']:.1f}",
            flush=True,
        )
        con = eval_official(
            engine, samples, constrained=True, out_dir=depth_dir, tag="constrained"
        )
        print(
            f"  official constrained   parse={con['parse_rate']:.2f} "
            f"lat={con['mean_latency_s']:.2f}s tok={con['mean_generated_tokens']:.1f}",
            flush=True,
        )
        inter = None
        if not args.official_only:
            inter_u = eval_interactive(
                engine, samples, constrained=False, max_turns=args.interactive_max_turns
            )
            inter_c = eval_interactive(
                engine, samples, constrained=True, max_turns=args.interactive_max_turns
            )
            print(
                f"  interactive turn0_tool u={inter_u['turn0_tool_rate']:.2f} "
                f"c={inter_c['turn0_tool_rate']:.2f} "
                f"success u={inter_u['success_rate']:.2f} c={inter_c['success_rate']:.2f}",
                flush=True,
            )
            inter = {"unconstrained": inter_u, "constrained": inter_c}
        report["by_depth"][str(d)] = {
            "official": {"unconstrained": uncon, "constrained": con},
            "interactive": inter,
        }

    if not args.skip_sokoban:
        print("=== Sokoban gate (depth 2) ===", flush=True)
        engine.set_depth(2)
        report["sokoban"] = eval_sokoban_gate(engine, seeds=[15, 22, 40, 1])
        print(report["sokoban"]["reason"], "valid_action_rate=", report["sokoban"]["valid_action_rate"], flush=True)

    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("Wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
