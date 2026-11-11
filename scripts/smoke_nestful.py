#!/usr/bin/env python3
"""Smoke-test NESTful official + interactive adapters with Ouro."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alc.jsonlog.jsonl_logger import JSONLLogger
from alc.nestful.official_eval import (
    load_nestful_samples,
    run_official_inference,
    score_with_official_scorer,
    write_predictions_jsonl,
)
from alc.nestful.interactive import DEFAULT_INTERACTIVE_GEN, run_interactive_episode
from alc.nestful.official_eval import DEFAULT_OFFICIAL_GEN
from alc.ouro.inference import GenerationConfig, OuroEngine


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "smoke_nestful.yaml"))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = args.device or cfg.get("device", "cuda:2")
    engine = OuroEngine(model_id=cfg["model_id"], depth=int(cfg["depth"]), device=device)
    # Prefer YAML overrides; fall back to validated official defaults.
    gen_kwargs = dict(DEFAULT_OFFICIAL_GEN)
    gen_kwargs.update(cfg.get("generation") or {})
    gen = GenerationConfig(**gen_kwargs)
    samples = load_nestful_samples(limit=int(cfg.get("limit", 3)))
    out_dir = Path(cfg.get("output_dir", "outputs/smoke/nestful"))
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = cfg.get("mode", "both")
    for stale in ("official_turns.jsonl", "interactive_turns.jsonl"):
        p = out_dir / stale
        if p.exists():
            p.unlink()

    summary = {"official": None, "interactive": None}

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
        pred_path = write_predictions_jsonl(str(out_dir / "official_preds.jsonl"), preds)
        metrics = score_with_official_scorer(preds)
        with open(out_dir / "official_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        summary["official"] = {"pred_path": pred_path, "metrics": metrics}

    if mode in ("interactive", "both"):
        inter_results = []
        with JSONLLogger(str(out_dir / "interactive_turns.jsonl")) as logger:
            for sample in samples:
                inter_kwargs = dict(DEFAULT_INTERACTIVE_GEN)
                inter_cfg = cfg.get("interactive") or {}
                if "max_new_tokens" in inter_cfg:
                    inter_kwargs["max_new_tokens"] = inter_cfg["max_new_tokens"]
                ep = run_interactive_episode(
                    engine,
                    sample,
                    max_turns=int(inter_cfg.get("max_turns", 6)),
                    gen_config=GenerationConfig(**inter_kwargs),
                    logger=logger,
                    constrained_decoding=constrained,
                )
                inter_results.append(
                    {
                        "sample_id": ep.sample_id,
                        "success": ep.success,
                        "predicted_answer": ep.predicted_answer,
                        "gold_answer": ep.gold_answer,
                        "turns": ep.turns,
                        "metric_family": ep.metric_family,
                    }
                )
        win = sum(1 for r in inter_results if r["success"]) / max(1, len(inter_results))
        inter_metrics = {
            "metric_family": "nestful_interactive",
            "n": len(inter_results),
            "success_rate": win,
            "note": "Separate from official NESTful scorer metrics.",
        }
        with open(out_dir / "interactive_metrics.json", "w", encoding="utf-8") as f:
            json.dump({"metrics": inter_metrics, "episodes": inter_results}, f, indent=2, default=str)
        summary["interactive"] = inter_metrics

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
