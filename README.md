# Adaptive Latent Compute — Task A

Infrastructure for **Learning When and Where to Think — RL for Adaptive Latent Computation in Language Model Agents**.

Task A only: reusable Ouro inference, NESTful evaluation (official + interactive), RAGEN Sokoban rollouts, and structured JSONL logging. **No RL training / adaptive depth controllers yet** (interfaces only).

## Environment

```bash
# Inspected host: 6× RTX 3090, CUDA driver 13.x, Python via Miniconda
conda create -n alc python=3.12 -y
conda activate alc
pip install -r requirements.txt
pip install -e .
```

Pinned highlights (see `requirements.txt`):

- `transformers==4.57.1` (Ouro card still says `4.54.1`, but that window hits a KV-cache bug; HF discussion #14 verifies `4.57.1`)
- `torch==2.6.0`
- `gym` + `gym_sokoban` for RAGEN Sokoban (no full verl install)

Smoke results from this machine are summarized in `docs/SMOKE_REPORT.md`.
Format diagnosis: `docs/FORMAT_DIAGNOSIS.md` + `python scripts/diagnose_formats.py`.
Pinned versions: `docs/VERSIONS.md`, `requirements.lock.txt`, `environment.lock.yml`.

Vendored checkouts (unmodified):

```bash
bash scripts/bootstrap_vendors.sh
```

- `third_party/NESTFUL` — NESTful eval code/data (IBM upstream 404; public fork pinned)
- `third_party/RAGEN` — official `mll-lab-nu/RAGEN` (not `Kakitan-saikou/RAGENRL`)

See `third_party/README.md` and `*.COMMIT` pins.

## Ouro inference

Fixed recurrent depth `d ∈ {1,2,3,4}` via official HF config fields:

- `config.total_ut_steps = d`
- `config.early_exit_threshold = 1.0` (disable adaptive exit)

API: `alc.ouro.inference.OuroEngine`.

## Benchmarks

### NESTful

- **Official** (`metric_family=nestful_official`): oneshot generation with upstream Hammer2.0-7b JSON tool-call prompt/parser, scored by unmodified `third_party/NESTFUL/src/scorer.py`.
- **Interactive** (`metric_family=nestful_interactive`, separate metrics): one executable tool call per turn using upstream `executable_functions`, then continue; do not mix with official scores.

### RAGEN Sokoban

Episode rollouts via unmodified `ragen.env.sokoban.SokobanEnv` (loaded without verl). Success = upstream `info["success"]` (`boxes_on_target == num_boxes`).

## Smoke tests

Prefer a free GPU (e.g. `cuda:2` if 0–1 are occupied):

```bash
conda activate alc
cd /path/to/adaptive-latent-compute

# 1) Ouro depth verification + short generations
python scripts/smoke_ouro.py --config configs/smoke_ouro.yaml --device cuda:2

# 2) NESTful official + interactive (few samples)
python scripts/smoke_nestful.py --config configs/smoke_nestful.yaml --device cuda:2

# 3) Sokoban episodes
python scripts/smoke_sokoban.py --config configs/smoke_sokoban.yaml --device cuda:2
```

Eval configs (larger): `configs/eval_*.yaml` + `scripts/eval_*.py`.

## JSONL schema

Each turn logs: `benchmark`, `sample_id`, `turn`, `observation`, `action`,
`tool_feedback`, `depth`, `generated_tokens`, `latency_s`, `reward`, `success`,
`compute` (FLOPs estimate/measured + methodology). See `docs/FLOPS.md`.

## Future interfaces (unimplemented)

- `alc.interfaces.planner_executor` — planner / executor loop
- `alc.interfaces.rl` — depth controller, trajectory collector, policy updater

## Layout

```
alc/                 # our code
  ouro/              # Ouro engine + FLOPs helpers
  nestful/           # official + interactive adapters
  sokoban/           # RAGEN Sokoban rollout wrapper
  jsonlog/           # unified JSONL logger
  interfaces/        # stubs for later RL / planner work
configs/             # smoke + eval YAML
scripts/             # CLIs
third_party/         # pinned upstream checkouts (do not edit)
outputs/             # local results (gitignored)
```
