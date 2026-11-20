# Adaptive Latent Compute

**Learning When and Where to Think** — RL for adaptive latent computation in looped LM agents (Ouro-1.4B) vs a dense reference (Qwen3-1.7B), on Sokoban (RAGEN) and NESTful tool use.

Plans: `designs_to_do/` (master plan, common setup, RQ1–RQ4). Shared library: `alc/`. Study outputs: `experiments/*/`. Cross-study artifacts: `artifacts/registry.yaml`.

## Setup

```bash
conda create -n alc python=3.12 -y && conda activate alc
pip install -r requirements.txt && pip install -e .
bash scripts/bootstrap_vendors.sh
```

Vendors (pinned, do not edit): `third_party/NESTFUL`, `third_party/RAGEN`. Machine paths: gitignored `configs/common/paths_*.yaml` (`ALC_PATHS`).

## Layout

```
alc/                  # shared library (engines, envs, checkers, logging, SFT/RL stubs)
configs/common/       # splits, SFT/GRPO configs, path examples
experiments/          # common_setup, rq1_depth_sweep, rq2_*, rq3_*, rq4_*
designs_to_do/        # study plans
artifacts/             # registry of hand-offs (checkpoints, labels)
docs/                 # FLOPs, constrained decoding, …
third_party/          # upstream pins
outputs/              # raw logs / local runs (gitignored)
```

## Engines and eval

- **Ouro:** fixed depth `d∈{1..4}` and exit-gate τ via `alc.models.load_policy` / `OuroEngine`
- **Qwen:** same interface; depth ignored
- **NESTful:** official (single-shot) and interactive (multi-turn); do not mix metric families
- **Sokoban:** RAGEN env rollouts; success from `info["success"]`
- **Logging:** per-turn JSONL (`docs/FLOPS.md` for compute fields)

Example:

```bash
export ALC_PATHS=configs/common/paths_3090.yaml
export HF_HUB_OFFLINE=1 PYTHONPATH=.
python experiments/rq1_depth_sweep/scripts/run_eval_a.py --policy ouro_sft --depth 4 --env all
```

See each study’s `experiments/<study>/README.md` for full commands and reports.
