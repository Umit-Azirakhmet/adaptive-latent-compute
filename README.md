# Adaptive Latent Compute — Task A

Infrastructure for **Learning When and Where to Think — RL for Adaptive Latent Computation in Language Model Agents**.

Reusable Ouro inference, NESTful evaluation (official + interactive), RAGEN Sokoban rollouts, and structured JSONL logging. **No RL training / adaptive depth controllers yet** (interfaces only).

## Setup

```bash
conda create -n alc python=3.12 -y
conda activate alc
pip install -r requirements.txt
pip install -e .
bash scripts/bootstrap_vendors.sh
```

Pinned highlights (`requirements.txt`):

- `transformers==4.57.1` (Ouro card’s `4.54.1` hits a KV-cache bug; HF discussion #14)
- `torch==2.6.0`
- `gym` + `gym_sokoban` for RAGEN Sokoban (no full verl install)

Vendors (unmodified): `third_party/NESTFUL`, `third_party/RAGEN` — see `third_party/README.md` and `*.COMMIT` pins.

## Ouro inference

Fixed recurrent depth `d ∈ {1,2,3,4}` via:

- `config.total_ut_steps = d`
- `config.early_exit_threshold = 1.0` (disable adaptive exit)

API: `alc.ouro.inference.OuroEngine`.

## Benchmarks

### NESTful

- **Official** (`metric_family=nestful_official`): oneshot JSON tool-call array, scored by unmodified `third_party/NESTFUL/src/scorer.py`.
- **Interactive** (`metric_family=nestful_interactive`): one executable tool call per turn; do not mix with official scores.

Optional true constrained decoding: `docs/CONSTRAINED_DECODING.md`.

### RAGEN Sokoban

Episode rollouts via unmodified `ragen.env.sokoban.SokobanEnv` (loaded without verl). Success = `info["success"]`.

## Eval

```bash
conda activate alc
python scripts/eval_nestful.py --config configs/eval_nestful.yaml --device cuda:2
python scripts/eval_sokoban.py --config configs/eval_sokoban.yaml --device cuda:2
```

Constrained A/B: `python scripts/compare_constrained.py`.

## JSONL schema

Each turn logs: `benchmark`, `sample_id`, `turn`, `observation`, `action`,
`tool_feedback`, `depth`, `generated_tokens`, `latency_s`, `reward`, `success`,
`compute` (see `docs/FLOPS.md`).

## Layout

```
alc/                 # library code
configs/             # eval YAML
scripts/             # eval + vendor bootstrap
docs/                # FLOPs, constrained decoding, agent diagrams
third_party/         # pinned upstream checkouts (do not edit)
outputs/             # local results (gitignored)
```

Future stubs (unimplemented): `alc.interfaces.planner_executor`, `alc.interfaces.rl`.
