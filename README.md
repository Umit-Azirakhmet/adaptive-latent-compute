# Adaptive Latent Compute (`alc`)

Shared library for **Learning When and Where to Think: RL for Adaptive Latent Computation in
Looped LM Agents** — Ouro-1.4B (looped, depth 1–4) vs Qwen3-1.7B-Base (dense) on multi-turn
Sokoban (RAGEN) and NESTful tool use. Plans: `designs_to_do/` (00 master plan, 01 common setup, RQ1–RQ4).

Stage 0–1 (common setup + SFT) status, decisions and verification:
`experiments/common_setup/report/` (`DECISIONS.md`, `VERIFY.md`, `common_setup_report.pdf`).

**Status: G1 passed** (val, greedy): `ouro_sft` d=4 — Sokoban-easy 66.8 %, NESTful-2 75.4 %;
`qwen_sft` — 52.8 %, 73.8 %. Both adapters are `status: ready` in `artifacts/registry.yaml`.
Known caveats: Ouro d=1 is unusable after SFT; Qwen does not emit `<|im_end|>` (DECISIONS D18).

## 1. Environment

```bash
conda create -n alc python=3.12 -y && conda activate alc
pip install -r requirements.lock.txt      # exact pins
pip install -e .
bash scripts/bootstrap_vendors.sh         # third_party/NESTFUL + RAGEN at the pinned commits (never edit them)
pip check
```

Pins that matter (see `requirements.lock.txt`, `docs/VERSIONS.md`):

| Package | Pin | Why |
|---|---|---|
| `transformers` | **4.57.1** | 4.54.1 (Ouro card) crashes with `UniversalTransformerCache.key_cache` |
| `torch` | 2.6.0 | |
| `huggingface_hub` | **≥0.34, <1.0** (0.36.2) | ⚠️ transformers 4.57.1 does **not** work with huggingface_hub 1.x/2.x |
| `peft` | 0.17.1 | LoRA adapters; verified with transformers 4.57.1 |
| `numpy` / `gym` | 1.26.4 / 0.26.2 | RAGEN Sokoban (`gym_sokoban`, `setuptools<70`) |

**Never `pip install -U`.** If you add a package, pick a version compatible with these pins,
re-run `pip check`, and add it to `requirements.lock.txt`.

## 2. Paths and devices (`configs/common/paths.yaml`)

Nothing in `alc/` hard-codes a model path or GPU; everything goes through `alc.paths.get_paths()`:

```yaml
model_root: /backup/users/achowd10/models                     # env: ALC_MODEL_ROOT
base_models:
  ouro: /backup/users/achowd10/models/base/Ouro-1.4B
  qwen: /backup/users/achowd10/models/base/Qwen3-1.7B-Base
adapters: /backup/users/achowd10/models/adapters              # env: ALC_ADAPTERS
outputs:  outputs                                             # env: ALC_OUTPUTS
device:   cuda:0                                              # env: ALC_DEVICE
```

Base models are local and loaded with `HF_HUB_OFFLINE=1` (set automatically); exact revisions are in
`<model_root>/base/REVISIONS.txt`. Models are never downloaded by this code.

**On the RTX 3090 machine:** pick a free GPU with `CUDA_VISIBLE_DEVICES` (then `cuda:0` is that GPU).
If `/backup` is mounted, that's all you need. Otherwise copy `base/` and `adapters/` to your disk and
use an override file:

```bash
cp configs/common/paths_3090.example.yaml configs/common/paths_3090.yaml   # edit model_root
export ALC_PATHS=configs/common/paths_3090.yaml CUDA_VISIBLE_DEVICES=2
```

Storage layout under `model_root` (adapters are LoRA only — load base + adapter):

```
base/{Ouro-1.4B, Qwen3-1.7B-Base, REVISIONS.txt}      read-only
adapters/{ouro_sft, qwen_sft}/                        adapter_config.json, adapter_model.safetensors, ALC_CARD.json
```

## 3. Using a policy (the only entry point teammates need)

```python
from alc.models import load_policy
from alc.sokoban.env import SokobanTask
from alc.splits import sokoban_seeds

pol = load_policy("ouro_sft", depth=2)      # or "qwen_sft", "ouro_base", "qwen_base", or a path
env = SokobanTask()
env.reset(sokoban_seeds("val", "easy")[0], "easy")
done = False
while not done:
    res = pol.generate(env.context(), env.gen_config())          # depth=... per call is optional
    obs, reward, done, info = env.step(res.text)                 # info: valid, success, turn_type, correct
lp = pol.logprobs(env.context(), "Up</answer>", per_loop=True)   # [4, T] per-loop log-probs (Ouro)
h1 = pol.first_loop_state(env.context())                         # [2048] loop-1 state (Ouro, RQ3)
pol.set_depth(4, exit_threshold=0.5)                             # Ouro exit gate (realized loops logged)
```

`load_policy(name, trainable=True)` keeps an un-merged PEFT model with trainable LoRA weights (RL).
A whole logged episode: `alc.rollout.run_episode(pol, env, seed, difficulty, logger=JSONLLogger(...))`.

Interfaces (frozen at G0): `alc/interfaces/` — `PolicyEngine`, `Environment`, `Checker`,
`Trainer` + pluggable `LossFn`, logging (`TurnRecord`/`EpisodeRecord` in `alc/jsonlog`).
Envs: `alc.sokoban.env.SokobanTask` (easy/medium/hard), `alc.nestful.env.NestfulInteractiveTask`.
Checkers: `alc.checker.sokoban`, `alc.checker.nestful`; turn types: `alc.turns.labeler`.
Frozen splits: `configs/common/eval_splits.yaml` via `alc.splits`.
FLOPs: `alc/ouro/flops.py` (`docs/FLOPS.md`). The two NESTful metric families
(`nestful_official`, `nestful_interactive`) are never mixed.

## 4. Tests

```bash
pytest -q                       # everything (GPU tests run when CUDA is available)
ALC_SKIP_GPU_TESTS=1 pytest -q  # CPU-only subset
```

GPU tests (`tests/test_*_gpu.py`) load the local base models (~3 GB each).

## 5. Reproducing Stage 0–1

```bash
python scripts/smoke_ouro.py                                         # depth verification (192/384/576/768 layer calls)
python experiments/common_setup/scripts/build_eval_splits.py         # frozen splits (deterministic)
python experiments/common_setup/scripts/build_sft_data.py            # SFT data -> outputs/data/sft
python experiments/common_setup/scripts/run_sft.py --stats           # token stats + shared drop list
python experiments/common_setup/scripts/run_sft.py --model ouro      # -> adapters/ouro_sft
python experiments/common_setup/scripts/run_sft.py --model qwen      # -> adapters/qwen_sft
python experiments/common_setup/scripts/eval_g1.py --policy ouro_sft --depths 1,2,3,4
python experiments/common_setup/analysis/make_figures.py
cd experiments/common_setup/report && tectonic main.tex               # or latexmk -pdf main.tex
```

Older Task A docs: `docs/` (`TASK_A_WORK_REPORT.md` is partly outdated; see its banner).
