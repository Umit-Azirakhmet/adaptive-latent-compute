#!/usr/bin/env python3
"""Smoke-test Ouro fixed-depth inference and verify depth changes compute."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alc.jsonlog.jsonl_logger import JSONLLogger, TurnRecord  # noqa: E402
from alc.ouro.inference import GenerationConfig, OuroEngine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "smoke_ouro.yaml"))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = args.device or cfg.get("device", "cuda:2")
    engine = OuroEngine(model_id=cfg["model_id"], depth=int(cfg["depths"][0]), device=device)
    verify = engine.verify_depth_changes_compute(
        prompt=cfg.get("verify_prompt", "Explain briefly what 2+2 equals."),
        depths=tuple(cfg.get("depths", [1, 2, 3, 4])),
        max_new_tokens=int(cfg.get("max_new_tokens", 32)),
    )
    print(json.dumps(verify, indent=2))

    out_path = cfg.get("output_jsonl", "outputs/smoke/ouro_depth.jsonl")
    # Rewrite smoke log each run (avoid append pollution across parser iterations).
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if Path(out_path).exists():
        Path(out_path).unlink()
    gen = GenerationConfig(**cfg.get("generation", {}))
    with JSONLLogger(out_path) as logger:
        for row in verify["rows"]:
            engine.set_depth(row["depth"])
            r = engine.generate(cfg.get("verify_prompt", "2+2=?"), gen_config=gen)
            logger.log(
                TurnRecord(
                    benchmark="ouro_smoke",
                    sample_id=f"depth{row['depth']}",
                    turn=0,
                    observation=cfg.get("verify_prompt"),
                    action=r.text,
                    tool_feedback=None,
                    depth=r.depth,
                    generated_tokens=r.generated_tokens,
                    latency_s=r.latency_s,
                    reward=None,
                    success=None,
                    compute=r.compute,
                    prompt_tokens=r.prompt_tokens,
                    metric_family="ouro_depth_verify",
                    meta={
                        "verify_row": row,
                        "verified": verify["verified"],
                        "recurrent_compute_verified": verify.get("recurrent_compute_verified"),
                        "verification_method": verify.get("verification_method"),
                    },
                )
            )
    print(f"Wrote {out_path}")
    print(f"RECURRENT_COMPUTE_VERIFIED={verify.get('recurrent_compute_verified')}")
    print(f"DEPTH_VERIFIED={verify['verified']}")
    if not verify.get("recurrent_compute_verified"):
        print(
            "WARNING: UT hook counts did not scale cleanly with depth.",
            file=sys.stderr,
        )
        sys.exit(2)
    if not verify["verified"]:
        print(
            "WARNING: recurrent UT verified but latency effect weak; see rows.",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
