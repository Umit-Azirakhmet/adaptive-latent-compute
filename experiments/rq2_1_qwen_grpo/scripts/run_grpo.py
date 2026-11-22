#!/usr/bin/env python3
"""RQ2.1: GRPO on Qwen3-1.7B (qwen_sft) — pilot (Gate G2) and full runs.

    # Gate G2 pilot: easy Sokoban, 50 steps, B=8, G=8
    python experiments/rq2_1_qwen_grpo/scripts/run_grpo.py --config experiments/rq2_1_qwen_grpo/configs/pilot_sokoban_easy.yaml
    # full runs
    python experiments/rq2_1_qwen_grpo/scripts/run_grpo.py --config experiments/rq2_1_qwen_grpo/configs/grpo_sokoban.yaml
    python experiments/rq2_1_qwen_grpo/scripts/run_grpo.py --config experiments/rq2_1_qwen_grpo/configs/grpo_nestful.yaml --seed 1
    # smoke test: 1 step, tiny batch; run id gets _smoke (final adapter still saved, for reload checks)
    python experiments/rq2_1_qwen_grpo/scripts/run_grpo.py --config .../pilot_sokoban_easy.yaml --smoke
    # resume
    python .../run_grpo.py --config ... --resume outputs/checkpoints/<run_id>_steps/step_0050

Raw logs → ``<outputs>/rq2_1_qwen_grpo/<run_id>/``; checkpoints → ``<outputs>/checkpoints/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.rl.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
