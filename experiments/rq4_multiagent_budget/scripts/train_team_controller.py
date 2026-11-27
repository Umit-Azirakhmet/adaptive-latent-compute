#!/usr/bin/env python3
"""Train the role-aware depth controller on team episodes (RQ4 spec §6, cheap version: backbone frozen).

    python .../train_team_controller.py --config experiments/rq4_multiagent_budget/configs/team_learned_lam0.2.yaml
    python .../train_team_controller.py --config ... --dry-run | --tiny

Same trainer as RQ3 (``alc.controller.reinforce.ControllerTrainer``: group-relative REINFORCE on depth choices, best
checkpoint by validation), with :class:`alc.multiagent.team.TeamRunner` as the episode collector and the shared budget B
from ``results/budget.json``. Team reward: R_task(executed moves) − λ·C_compute(all role turns); every role turn of an
episode gets the episode's advantage (spec §6). Budget-forced turns are not trained on.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/rq3_depth_controller/scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

RESULTS = ROOT / "experiments/rq4_multiagent_budget/results"
TINY = {"steps": 2, "tasks_per_step": 2, "group_size": 2, "max_turns": 2, "val_n_per_diff": 1, "val_every": 1,
        "save_every": 1, "batch_size": 8, "init": None}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--budget", default=None, help="number or 'none'; default results/budget.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args(argv)
    from train_controller import load_cfg

    from eval_team import instances, load_budget

    cfg = load_cfg(a.config, dict(TINY) if a.tiny else {})
    cfg["run_id"] = cfg["run_id"].replace("rq3_", "rq4_") + ("_tiny" if a.tiny else "")
    budget = 50.0 if a.tiny and a.budget is None else load_budget(a.budget)
    cfg["team_budget"] = budget
    from alc.paths import get_paths

    out = Path(a.out) if a.out else get_paths().outputs / "rq4_multiagent_budget" / "rl" / cfg["run_id"]
    vinst = [x for d in cfg.get("val_difficulties", []) for x in instances("val", d, int(cfg.get("val_n_per_diff", 16)))]
    print(json.dumps({k: v for k, v in cfg.items() if k != "_bases"}, default=str))
    print(f"run dir {out}; {cfg['steps']} steps x {cfg['tasks_per_step'] * cfg['group_size']} team episodes; "
          f"{len(vinst)} val boards every {cfg['val_every']} steps; budget {budget}")
    if a.dry_run:
        return 0
    import torch

    from alc.controller.reinforce import ControllerTrainer
    from alc.multiagent.team import TeamConfig, TeamRunner
    from alc.rl.curriculum import make_curriculum
    from alc.rl.rollout import EnvPool, make_env_factory

    if a.tiny:
        from alc.controller.testing import tiny_ouro_engine_real_tok

        eng = tiny_ouro_engine_real_tok(depth=4)
    else:
        from alc.models import load_policy

        eng = load_policy(cfg["policy_model"], device=a.device, depth=4)
    for p in eng.model.parameters():
        p.requires_grad_(False)
    pool = EnvPool(make_env_factory("sokoban"))
    tcfg = TeamConfig(budget=budget, **(cfg.get("team") or {}))
    cur = make_curriculum("sokoban", cfg.get("curriculum"), int(cfg["steps"]), seed=int(cfg.get("seed", 0)))

    def collect(rule, insts, gids):
        runner = TeamRunner(eng, rule, tcfg, batch_size=int(cfg.get("batch_size", 64)),
                            max_batch_tokens=cfg.get("max_batch_tokens"), store_features=True)
        return runner.run(pool, insts, group_ids=gids, lam=float(cfg["lam"]), max_turns=cfg.get("max_turns"))

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**cfg, "gpu": getattr(eng, "gpu", None)}, indent=2, default=str))
    tr = ControllerTrainer(cfg, collect, cur.sample, out, hidden_size=int(eng._causal().config.hidden_size), val_instances=vinst)
    if cfg.get("copy_role_rows") and tr.step == 0 and not (out / "ckpt" / "last.pt").exists():
        with torch.no_grad():
            w = tr.net.role.weight
            for r in range(1, w.shape[0]):
                w[r] = w[0]
    final = tr.train()
    if not a.tiny and not a.out:
        dest = RESULTS / "controllers"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(final, dest / f"{cfg['run_id']}.pt")
        if (out / "ckpt" / "best.pt").exists():
            shutil.copy2(out / "ckpt" / "best.pt", dest / f"{cfg['run_id']}_best.pt")
    print(f"done: {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
