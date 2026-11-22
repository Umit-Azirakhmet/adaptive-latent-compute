#!/usr/bin/env python3
"""RQ2.2: Ouro GRPO / RLTT with the shared trainer (``alc/rl``). Same CLI as RQ2.1's run_grpo.py.

    python experiments/rq2_2_ouro_grpo_rltt/scripts/run_rl.py --config experiments/rq2_2_ouro_grpo_rltt/configs/grpo_sokoban.yaml --smoke
    python experiments/rq2_2_ouro_grpo_rltt/scripts/run_rl.py --config experiments/rq2_2_ouro_grpo_rltt/configs/rltt_sokoban.yaml
    # override the loss on any config: --set loss=rltt
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.rl.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
