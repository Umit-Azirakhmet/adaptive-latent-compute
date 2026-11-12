#!/usr/bin/env python3
"""NESTful format diagnostics with controlled ablations (official vs interactive).

Device comes from configs/common/paths.yaml (or --device). Does not modify Sokoban / Ouro depth logic.
Does not silently repair invalid model outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alc.jsonlog.jsonl_logger import JSONLLogger
from alc.nestful.format_utils import parse_interactive_object, parse_official_json_list
from alc.nestful.interactive import (
    DEFAULT_INTERACTIVE_GEN,
    run_interactive_episode,
)
from alc.nestful.official_eval import (
    DEFAULT_OFFICIAL_GEN,
    build_official_prompt,
    load_nestful_samples,
    run_official_inference,
    score_with_official_scorer,
)
from alc.ouro.inference import GenerationConfig, OuroEngine


def _official_one(
    engine: OuroEngine,
    sample,
    *,
    anti_loop: bool,
    gen: GenerationConfig,
    prefill: bool = False,
) -> Dict[str, Any]:
    from alc.nestful.official_eval import OURO_ASSISTANT_PREFILL

    prompt = build_official_prompt(sample, icl_count=3, anti_loop=anti_loop)
    if prefill:
        prompt = prompt + OURO_ASSISTANT_PREFILL
    result = engine.generate(prompt, gen_config=gen)
    text = (OURO_ASSISTANT_PREFILL + result.text) if prefill else result.text
    ok, parsed, reason = parse_official_json_list(text)
    return {
        "sample_id": sample.sample_id,
        "ok": ok,
        "reason": reason,
        "n_calls": len(parsed) if parsed is not None else None,
        "generated_tokens": result.generated_tokens,
        "text": text,
        "gold_n_calls": len(sample.gold_output),
        "prefill": prefill,
    }


def _summarize_official(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    ok = sum(1 for r in rows if r["ok"])
    trunc = sum(1 for r in rows if r["reason"] == "truncated")
    return {
        "n": n,
        "valid_json_list": ok,
        "parse_rate": ok / max(1, n),
        "likely_truncated": trunc,
        "truncation_rate": trunc / max(1, n),
        "mean_gen_tokens": sum(r["generated_tokens"] for r in rows) / max(1, n),
    }


def run_official_ablations(engine: OuroEngine, samples, out_dir: Path) -> Dict[str, Any]:
    """Vary one factor at a time at fixed depth (engine.depth)."""
    ablations = {
        "baseline": dict(
            anti_loop=False,
            gen=GenerationConfig(max_new_tokens=320, do_sample=False, temperature=0.0),
        ),
        "char_stop_unsafe": dict(
            # Demonstrates nested-] false stop; kept for diagnosis only.
            anti_loop=False,
            gen=GenerationConfig(
                max_new_tokens=320, do_sample=False, temperature=0.0, stop_strings=["]"]
            ),
        ),
        "anti_loop_only": dict(
            anti_loop=True,
            gen=GenerationConfig(max_new_tokens=320, do_sample=False, temperature=0.0),
        ),
        "anti_loop_json_stop": dict(
            anti_loop=True,
            prefill=False,
            gen=GenerationConfig(
                max_new_tokens=320,
                do_sample=False,
                temperature=0.0,
                stop_on_complete_json_array=True,
            ),
        ),
        "anti_loop_json_stop_prefill": dict(
            anti_loop=True,
            prefill=True,
            gen=GenerationConfig(
                max_new_tokens=320,
                do_sample=False,
                temperature=0.0,
                stop_on_complete_json_array=True,
            ),
        ),
        "final_default": dict(
            anti_loop=True,
            prefill=True,
            gen=GenerationConfig(**DEFAULT_OFFICIAL_GEN),
        ),
    }
    report: Dict[str, Any] = {}
    for name, cfg in ablations.items():
        rows = [
            _official_one(
                engine,
                s,
                anti_loop=cfg["anti_loop"],
                gen=cfg["gen"],
                prefill=bool(cfg.get("prefill", False)),
            )
            for s in samples
        ]
        summary = _summarize_official(rows)
        report[name] = {"summary": summary, "rows": rows}
        # Persist generations for inspection (no repair).
        path = out_dir / f"official_ablation_{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[official:{name}] parse_rate={summary['parse_rate']:.3f} trunc={summary['truncation_rate']:.3f}")
    return report


def run_interactive_eval(engine: OuroEngine, samples, out_dir: Path) -> Dict[str, Any]:
    episodes = []
    log_path = out_dir / "interactive_turns.jsonl"
    if log_path.exists():
        log_path.unlink()
    with JSONLLogger(str(log_path)) as logger:
        for sample in samples:
            ep = run_interactive_episode(
                engine,
                sample,
                max_turns=6,
                gen_config=GenerationConfig(**DEFAULT_INTERACTIVE_GEN),
                logger=logger,
            )
            turn0_kind = None
            if ep.history:
                turn0_kind, _ = parse_interactive_object(
                    json.dumps(ep.history[0]["action"])
                    if "raw" not in ep.history[0]["action"]
                    else str(ep.history[0]["action"].get("raw", ""))
                )
                # Prefer structured classification from action keys.
                a0 = ep.history[0]["action"]
                if "final_answer" in a0:
                    turn0_kind = "final_answer"
                elif "name" in a0 and "arguments" in a0 and "label" in a0:
                    turn0_kind = "tool_call"
            episodes.append(
                {
                    "sample_id": ep.sample_id,
                    "success": ep.success,
                    "turns": ep.turns,
                    "tool_calls": ep.tool_calls,
                    "premature_finals": ep.premature_finals,
                    "turn0_kind": turn0_kind,
                    "predicted_answer": ep.predicted_answer,
                    "gold_answer": ep.gold_answer,
                }
            )
    n = len(episodes)
    tool_use = sum(1 for e in episodes if e["tool_calls"] > 0)
    turn0_tool = sum(1 for e in episodes if e["turn0_kind"] == "tool_call")
    premature = sum(e["premature_finals"] for e in episodes)
    success = sum(1 for e in episodes if e["success"])
    summary = {
        "n": n,
        "tool_use_rate": tool_use / max(1, n),
        "turn0_tool_call_rate": turn0_tool / max(1, n),
        "premature_final_events": premature,
        "success_rate": success / max(1, n),
        "episodes": episodes,
    }
    print(
        f"[interactive] tool_use_rate={summary['tool_use_rate']:.3f} "
        f"turn0_tool={summary['turn0_tool_call_rate']:.3f} "
        f"success={summary['success_rate']:.3f}"
    )
    return summary


def run_official_final_and_score(engine: OuroEngine, samples, out_dir: Path) -> Dict[str, Any]:
    preds = run_official_inference(
        engine,
        samples,
        icl_count=3,
        gen_config=GenerationConfig(**DEFAULT_OFFICIAL_GEN),
    )
    pred_path = out_dir / "official_preds_final.jsonl"
    with open(pred_path, "w", encoding="utf-8") as f:
        for row in preds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    format_rows = []
    for row in preds:
        ok, parsed, reason = parse_official_json_list(row["generated_text"])
        format_rows.append(
            {
                "sample_id": row["sample_id"],
                "ok": ok,
                "reason": reason,
                "n_calls": len(parsed) if parsed else None,
                "generated_tokens": row["generated_tokens"],
            }
        )
    fmt = _summarize_official(format_rows)
    metrics = score_with_official_scorer(preds)
    return {"format": fmt, "official_scorer": metrics, "pred_path": str(pred_path)}


def run_depth_sweep(model_id: str, device: str, samples, depths: List[int], out_dir: Path) -> Dict[str, Any]:
    sweep = {}
    for d in depths:
        depth_dir = out_dir / f"depth{d}"
        depth_dir.mkdir(parents=True, exist_ok=True)
        engine = OuroEngine(model_id=model_id, depth=d, device=device)
        official = run_official_final_and_score(engine, samples, depth_dir)
        interactive = run_interactive_eval(engine, samples, depth_dir)
        sweep[str(d)] = {
            "official_parse_rate": official["format"]["parse_rate"],
            "official_truncation_rate": official["format"]["truncation_rate"],
            "official_scorer": official["official_scorer"],
            "interactive_tool_use_rate": interactive["tool_use_rate"],
            "interactive_turn0_tool_call_rate": interactive["turn0_tool_call_rate"],
            "interactive_success_rate": interactive["success_rate"],
        }
        print(f"[depth={d}] official_parse={sweep[str(d)]['official_parse_rate']:.3f} "
              f"interactive_tool_use={sweep[str(d)]['interactive_tool_use_rate']:.3f}")
    return sweep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--model-id", default=None)  # None -> paths.yaml base_models.ouro
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--mode",
        choices=["ablate", "final", "depth_sweep", "all"],
        default="all",
    )
    args = parser.parse_args()

    out_dir = ROOT / "outputs" / "smoke" / "nestful_format"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = load_nestful_samples(limit=args.limit)

    report: Dict[str, Any] = {
        "model_id": args.model_id,
        "device": args.device,
        "limit": args.limit,
        "sample_ids": [s.sample_id for s in samples],
    }

    if args.mode in ("ablate", "all"):
        engine = OuroEngine(model_id=args.model_id, depth=args.depth, device=args.device)
        report["official_ablations_d2"] = run_official_ablations(engine, samples, out_dir)
        report["interactive_final_d2"] = run_interactive_eval(engine, samples, out_dir)
        report["official_final_d2"] = run_official_final_and_score(engine, samples, out_dir)

    if args.mode in ("depth_sweep", "all"):
        # Fresh engines per depth to avoid state bleed.
        report["depth_sweep"] = run_depth_sweep(
            args.model_id, args.device, samples, [1, 2, 3, 4], out_dir / "depth_sweep"
        )

    # Gate (format-focused; task success may remain low for untuned Ouro-1.4B).
    final_fmt = (
        report.get("official_final_d2", {}).get("format", {})
        or {}
    )
    inter = report.get("interactive_final_d2", {})
    report["ready_for_full_eval"] = bool(
        final_fmt.get("parse_rate", 0) >= 0.9
        and inter.get("turn0_tool_call_rate", 0) >= 0.9
    )
    report["limitation_note"] = (
        "Ouro-1.4B reaches ~90% official parse rate at depth=3 with the final "
        "config, but not at depth 1 (empty []) or reliably at depth 2 (loops). "
        "Interactive turn-0 tool format is strong at depth 2 (~0.9). Task success "
        "remains low without fine-tuning — see docs/FORMAT_DIAGNOSIS.md."
    )

    out_path = out_dir / "format_diagnosis.json"
    # Drop bulky generation texts from ablation rows in the summary JSON.
    slim = json.loads(json.dumps(report, default=str))
    if "official_ablations_d2" in slim:
        for name, block in slim["official_ablations_d2"].items():
            for row in block.get("rows", []):
                text = row.pop("text", "")
                row["text_preview"] = text[:160]
    out_path.write_text(json.dumps(slim, indent=2), encoding="utf-8")
    print(json.dumps({
        "official_final_parse_rate": final_fmt.get("parse_rate"),
        "interactive_turn0_tool_call_rate": inter.get("turn0_tool_call_rate"),
        "interactive_tool_use_rate": inter.get("tool_use_rate"),
        "ready_for_full_eval": report["ready_for_full_eval"],
        "out": str(out_path),
    }, indent=2))


if __name__ == "__main__":
    main()
