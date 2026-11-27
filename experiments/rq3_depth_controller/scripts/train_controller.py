#!/usr/bin/env python3
"""Train the RQ3 depth controller with REINFORCE on R_task − λ·C_compute (spec §4). Backbone frozen, greedy.

    python .../train_controller.py --config experiments/rq3_depth_controller/configs/pilot_sokoban_lam0.1.yaml
    python .../train_controller.py --config ... --dry-run      # resolved config + instance counts, no model
    python .../train_controller.py --config ... --tiny         # CPU smoke run: tiny random Ouro, 2 steps

Writes ``<outputs>/rq3_depth_controller/rl/<run_id>/`` (config.json, train_log.jsonl, val_log.jsonl,
rollouts.jsonl, ckpt/{last,step_XXXX,final}.pt) and copies the final controller to
``experiments/rq3_depth_controller/results/controllers/<run_id>.pt``. Re-running the same command resumes from
``ckpt/last.pt``. Training instances: train seeds / train split via the curriculum (easy+medium); in-training
validation: val ``tune`` instances (DECISIONS R4). No test data is touched.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

RESULTS = ROOT / "experiments/rq3_depth_controller/results"
TINY = {"steps": 2, "tasks_per_step": 2, "group_size": 2, "max_turns": 2, "val_n_per_diff": 1, "val_every": 1,
        "save_every": 1, "batch_size": 8, "feat_batch_size": 4}


def load_cfg(path: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from alc.rl.config import load_raw

    cfg = load_raw(path)
    cfg.update(overrides or {})
    for k in ("env", "lam", "steps"):
        if k not in cfg:
            raise SystemExit(f"config {path} has no {k!r}")
    cfg.setdefault("run_id", f"rq3_{Path(path).stem}_s{cfg.get('seed', 0)}")
    return cfg


def val_instances(env: str, diffs: List[str], n: int) -> List[Any]:
    from build_val_labels import val_role

    from alc.splits import nestful_ids, sokoban_seeds

    out = []
    for d in diffs:
        if env == "sokoban":
            ids = [s for s in sokoban_seeds("val", d) if val_role(f"sokoban-{d}-{s}") == "tune"]
        else:
            ids = [i for i in nestful_ids("val", d) if val_role(i) == "tune"]
        out += [(i, d) for i in ids[:n]]
    return out


def run_dir(run_id: str) -> Path:
    from alc.paths import get_paths

    return get_paths().outputs / "rq3_depth_controller" / "rl" / run_id


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="CPU smoke run with a tiny random Ouro (no real weights)")
    ap.add_argument("--out", default=None, help="override the run directory")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides (YAML values)")
    a = ap.parse_args(argv)
    over: Dict[str, Any] = dict(TINY) if a.tiny else {}
    if a.seed is not None:
        over["seed"] = a.seed
    import yaml

    for kv in a.set:
        k, _, v = kv.partition("=")
        over[k] = yaml.safe_load(v)
    cfg = load_cfg(a.config, over)
    if a.tiny:
        cfg["run_id"] = cfg["run_id"] + "_tiny"
    out = Path(a.out) if a.out else run_dir(cfg["run_id"])
    vinst = val_instances(cfg["env"], list(cfg.get("val_difficulties") or []), int(cfg.get("val_n_per_diff", 32)))
    B, G = int(cfg.get("tasks_per_step", 16)), int(cfg.get("group_size", 8))
    print(json.dumps({k: v for k, v in cfg.items() if k != "_bases"}, default=str))
    print(f"run dir {out}\n{cfg['steps']} steps x {B * G} episodes; {len(vinst)} val episodes every "
          f"{cfg.get('val_every')} steps")
    if a.dry_run:
        return 0
    import torch

    from alc.controller.reinforce import ControllerTrainer
    from alc.controller.rollout import collect_controlled_episodes
    from alc.rl.curriculum import make_curriculum
    from alc.rl.rewards import make_reward_fn
    from alc.rl.rollout import EnvPool, make_env_factory

    if a.tiny:
        from alc.controller.testing import tiny_ouro_engine_real_tok

        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
        eng = tiny_ouro_engine_real_tok(depth=4)
    else:
        from alc.models import load_policy

        eng = load_policy(cfg["policy_model"], device=a.device, depth=4)
    for p in eng.model.parameters():
        p.requires_grad_(False)
    hidden = int(eng._causal().config.hidden_size)
    pool = EnvPool(make_env_factory(cfg["env"]))
    reward = make_reward_fn(cfg["env"])
    cur = make_curriculum(cfg["env"], cfg.get("curriculum"), int(cfg["steps"]), seed=int(cfg.get("seed", 0)))

    def collect(rule, instances, group_ids):
        return collect_controlled_episodes(eng, pool, instances, rule=rule, group_ids=group_ids, reward_fn=reward,
                                           lam=float(cfg["lam"]), store_features=True,
                                           batch_size=int(cfg.get("batch_size", 64)),
                                           max_batch_tokens=cfg.get("max_batch_tokens"),
                                           feat_batch_size=int(cfg.get("feat_batch_size", 16)),
                                           max_turns=cfg.get("max_turns"),
                                           reuse_loop1=bool(cfg.get("reuse_loop1", True)))

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**cfg, "backbone_adapter": getattr(eng, "adapter_path", None),
                                                 "gpu": getattr(eng, "gpu", None)}, indent=2, default=str))
    tr = ControllerTrainer(cfg, collect, cur.sample, out, hidden_size=hidden, val_instances=vinst)
    final = tr.train()
    dest = RESULTS / "controllers" / f"{cfg['run_id']}.pt"
    if not a.tiny and not a.out:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(final, dest)
        print(f"copied {final} -> {dest}")
        best = out / "ckpt" / "best.pt"
        if best.exists():  # best validation score (argmax success − λ·C), steps ≥ 1
            shutil.copy2(best, dest.with_name(f"{cfg['run_id']}_best.pt"))
            print(f"copied {best} -> {dest.with_name(cfg['run_id'] + '_best.pt')}")
    print(f"done: {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
