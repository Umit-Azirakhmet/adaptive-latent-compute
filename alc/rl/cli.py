"""Shared RL entry point (RQ2.1 ``run_grpo.py`` and RQ2.2 ``run_rl.py`` are thin wrappers).

    python -m alc.rl.cli --config <run.yaml> [--seed N] [--steps N] [--smoke] [--resume CKPT]
                         [--set key=value ...] [--device cuda:0]

``--smoke``: 1 step, B=2, G=4, 4 val instances per difficulty, run id + ``_smoke`` (explicit
``--set`` values win; the final adapter is still saved for reload checks).
``ALC_GPU_MEM_GB=24`` caps GPU memory to emulate an RTX 3090 on a bigger card.
Raw logs → ``<outputs>/<study>/<run_id>/``; checkpoints → ``ALC_RL_CKPT_ROOT`` > config
``ckpt_root`` (relative = under ``<adapters>``) > ``<outputs>/checkpoints/``.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

from alc.paths import get_paths, rl_checkpoint_root  # noqa: E402
from alc.rl.config import load_config  # noqa: E402
from alc.rl.policy_setup import build_rl_policy  # noqa: E402
from alc.rl.trainer import GRPOTrainer  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="overrides seed and the run id suffix _s{seed}")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", default=None, help="checkpoint dir with trainer_state.pt")
    ap.add_argument("--smoke", action="store_true",
                    help="1 step, B=2, G=4, 8 val instances; run id gets a _smoke suffix")
    ap.add_argument("--set", nargs="*", default=[], help="extra overrides key=value (YAML values)")
    args = ap.parse_args(argv)

    import yaml

    over = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)
    if args.steps is not None:
        over["steps"] = args.steps
    cfg = load_config(args.config, over)
    if args.seed is not None:
        cfg.seed = args.seed
        cfg.run_id = re.sub(r"_s\d+$", "", cfg.run_id) + f"_s{args.seed}"
    if args.smoke:  # small defaults; explicit --set / --steps values win
        for k, v in {"steps": 1, "tasks_per_step": 2, "group_size": 4, "val_every": 1, "save_every": 0}.items():
            if k not in over:
                setattr(cfg, k, v)
        cfg.val = {**cfg.val, "n_per_difficulty": 4}
        cfg.run_id += "_smoke"
    if not cfg.run_id:
        raise SystemExit("config needs a run_id")

    p = get_paths()
    out_dir = p.outputs / cfg.study / cfg.run_id
    if out_dir.exists() and not args.resume and any(out_dir.iterdir()):
        if not args.smoke:
            raise SystemExit(f"{out_dir} exists; pass --resume <ckpt> or delete it")
        for f in out_dir.iterdir():
            f.unlink()
    ckpt_root = rl_checkpoint_root(cfg.ckpt_root, p)
    print(json.dumps({"run_id": cfg.run_id, "ckpt_root": str(ckpt_root), "env": cfg.env, "steps": cfg.steps, "B": cfg.tasks_per_step,
                      "G": cfg.group_size, "rollout_budget": cfg.rollout_budget, "out": str(out_dir)}), flush=True)

    cap = os.environ.get("ALC_GPU_MEM_GB")  # e.g. 24: emulate an RTX 3090 on a bigger GPU
    if cap:
        import torch

        dev = torch.device(args.device or p.device)
        total = torch.cuda.get_device_properties(dev).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(cap) / total), dev)
        print(f"GPU memory capped at {cap} GB of {total:.0f} GB", flush=True)
    policy = build_rl_policy(cfg, device=args.device)
    policy.model.print_trainable_parameters()
    wb = None
    if (cfg.wandb or {}).get("enabled"):
        import wandb

        wb = wandb.init(project=cfg.wandb.get("project", "alc"), name=cfg.run_id, config=cfg.to_dict())
    trainer = GRPOTrainer(policy, cfg, out_dir=out_dir, ckpt_root=ckpt_root, logger=wb)
    if args.resume:
        trainer.resume(Path(args.resume))
    summary = trainer.train()
    print(json.dumps(summary, indent=2, default=str), flush=True)
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
