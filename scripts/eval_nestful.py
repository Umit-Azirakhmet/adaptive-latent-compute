#!/usr/bin/env python3
"""Run NESTful official and/or interactive evaluation with fixed Ouro depth."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alc.jsonlog.jsonl_logger import JSONLLogger
from alc.nestful.interactive import run_interactive_episode
from alc.nestful.official_eval import (
    load_nestful_samples,
    run_official_inference,
    score_with_official_scorer,
    write_predictions_jsonl,
)
from alc.ouro.inference import GenerationConfig, OuroEngine


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "eval_nestful.yaml"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mode", choices=["official", "interactive", "both"], default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = args.device or cfg.get("device", "cuda:2")
    limit = args.limit if args.limit is not None else cfg.get("limit")
    mode = args.mode or cfg.get("mode", "official")
    engine = OuroEngine(model_id=cfg["model_id"], depth=int(cfg["depth"]), device=device)
    gen = GenerationConfig(**cfg.get("generation", {}))
    samples = load_nestful_samples(limit=limit)
    out_dir = Path(cfg.get("output_dir", "outputs/eval/nestful"))
    out_dir.mkdir(parents=True, exist_ok=True)

    constrained = bool(cfg.get("constrained_decoding", False))

    if mode in ("official", "both"):
        with JSONLLogger(str(out_dir / "official_turns.jsonl")) as logger:
            preds = run_official_inference(
                engine,
                samples,
                icl_count=int(cfg.get("icl_count", 3)),
                gen_config=gen,
                logger=logger,
                constrained_decoding=constrained,
            )
        write_predictions_jsonl(str(out_dir / "official_preds.jsonl"), preds)
        metrics = score_with_official_scorer(preds)
        with open(out_dir / "official_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print("OFFICIAL", json.dumps(metrics, indent=2))

    if mode in ("interactive", "both"):
        results = []
        with JSONLLogger(str(out_dir / "interactive_turns.jsonl")) as logger:
            for sample in samples:
                ep = run_interactive_episode(
                    engine,
                    sample,
                    max_turns=int(cfg.get("interactive", {}).get("max_turns", 8)),
                    gen_config=gen,
                    logger=logger,
                    constrained_decoding=constrained,
                )
                results.append(
                    {
                        "sample_id": ep.sample_id,
                        "success": ep.success,
                        "predicted_answer": ep.predicted_answer,
                        "gold_answer": ep.gold_answer,
                        "turns": ep.turns,
                    }
                )
        metrics = {
            "metric_family": "nestful_interactive",
            "n": len(results),
            "success_rate": sum(r["success"] for r in results) / max(1, len(results)),
        }
        with open(out_dir / "interactive_metrics.json", "w", encoding="utf-8") as f:
            json.dump({"metrics": metrics, "episodes": results}, f, indent=2, default=str)
        print("INTERACTIVE", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
