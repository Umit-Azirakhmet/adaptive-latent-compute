#!/usr/bin/env python3
"""Diagnose NESTful/Sokoban action-format compliance before full evaluation."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alc.nestful.interactive import run_interactive_episode
from alc.nestful.official_eval import (
    load_nestful_samples,
    run_official_inference,
)
from alc.ouro.inference import GenerationConfig, OuroEngine
from alc.sokoban.rollout import parse_ragen_actions, run_sokoban_episode


def _json_list_ok(text: str) -> bool:
    t = re.sub(r"```json|```", "", text).strip()
    try:
        obj = json.loads(t)
        return isinstance(obj, list) and all(isinstance(x, dict) and "name" in x for x in obj)
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--model-id", default="ByteDance/Ouro-1.4B")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()

    engine = OuroEngine(model_id=args.model_id, depth=args.depth, device=args.device)
    gen = GenerationConfig(max_new_tokens=1024, do_sample=False, temperature=0.0)
    samples = load_nestful_samples(limit=args.limit)

    official = run_official_inference(engine, samples, icl_count=3, gen_config=gen)
    official_ok = sum(1 for r in official if _json_list_ok(r["generated_text"]))
    trunc = sum(
        1
        for r in official
        if (not _json_list_ok(r["generated_text"]))
        and r["generated_text"].strip().startswith("[")
        and not r["generated_text"].strip().endswith("]")
    )

    interactive_stats = {"episodes": 0, "tool_before_final": 0, "premature_final": 0, "success": 0}
    for sample in samples:
        ep = run_interactive_episode(
            engine,
            sample,
            max_turns=6,
            gen_config=GenerationConfig(max_new_tokens=256, do_sample=False, temperature=0.0),
        )
        interactive_stats["episodes"] += 1
        interactive_stats["success"] += int(ep.success)
        used_tool = any(
            isinstance(h.get("feedback"), dict) and h["feedback"].get("status") == "ok"
            for h in ep.history
        )
        premature = any(
            isinstance(h.get("feedback"), dict) and h["feedback"].get("status") == "protocol_error"
            for h in ep.history
        )
        interactive_stats["tool_before_final"] += int(used_tool)
        interactive_stats["premature_final"] += int(premature)

    sokoban = {"episodes": 0, "turns": 0, "valid_action_turns": 0, "actions_executed": 0}
    for seed in range(args.limit):
        ep = run_sokoban_episode(
            engine,
            seed=seed,
            max_turn=3,
            enable_think=False,
            gen_config=GenerationConfig(max_new_tokens=64, do_sample=False, temperature=0.0),
            env_kwargs=dict(dim_room=(6, 6), num_boxes=1, max_steps=100, search_depth=10),
        )
        sokoban["episodes"] += 1
        sokoban["actions_executed"] += ep.num_actions
        for h in ep.history:
            sokoban["turns"] += 1
            _, names = parse_ragen_actions(h["llm_raw"], enable_think=False)
            if names:
                sokoban["valid_action_turns"] += 1

    report = {
        "nestful_official": {
            "n": len(official),
            "valid_json_list": official_ok,
            "likely_truncated": trunc,
            "parse_rate": official_ok / max(1, len(official)),
        },
        "nestful_interactive": {
            **interactive_stats,
            "tool_use_rate": interactive_stats["tool_before_final"]
            / max(1, interactive_stats["episodes"]),
        },
        "ragen_sokoban": {
            **sokoban,
            "valid_action_turn_rate": sokoban["valid_action_turns"] / max(1, sokoban["turns"]),
        },
        "ready_for_full_eval": False,
        "notes": (
            "Set ready_for_full_eval manually after thresholds are met. "
            "See docs/FORMAT_DIAGNOSIS.md."
        ),
    }
    # Conservative gate for infra readiness signal (not competence).
    report["ready_for_full_eval"] = (
        report["nestful_official"]["parse_rate"] >= 0.5
        and report["nestful_interactive"]["tool_use_rate"] >= 0.3
        and report["ragen_sokoban"]["valid_action_turn_rate"] >= 0.5
    )
    out = ROOT / "outputs" / "smoke" / "format_diagnosis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
