# Task A Work Report

> **Status (2026-11-11, Stage 0): partly outdated.** Still accurate: the design of the
> Ouro/NESTful/Sokoban pipelines and the Task A measurements. Superseded:
> (1) the FLOPs formula in §4.3 was 4× too low — now `2·P_block·d·(prefill+gen) + 2·P_head·gen`
> (`docs/FLOPS.md`); (2) the JSON-array stopper never fired with the `[` prefill and missed text after `]`;
> (3) `GenerationConfig` overrides replaced all defaults; (4) `SIGALRM` tool timeouts failed off the
> main thread (now subprocess workers); (5) the host is now an A100 (`cuda:0` via `configs/common/paths.yaml`),
> and the model loads from a local path, not the hub; (6) the push in §10.1 has happened.
> Current status and all Stage 0 changes: `experiments/common_setup/report/` (VERIFY.md, DECISIONS.md).

**Project:** Learning When and Where to Think — RL for Adaptive Latent Computation in Language Model Agents  
**Scope completed:** Task A only — reusable evaluation infrastructure (no RL training, no adaptive depth controllers)  
**Host:** 6× RTX 3090, CUDA driver 13.x; experiments on `cuda:2`  
**Env:** conda `alc`, Python 3.12  
**Date range:** 2026-11-08 → 2026-11-09  

This document is a detailed record of what was built, how upstreams were integrated, what broke, how it was fixed, and what the measured outcomes were. Companion docs:

| Doc | Purpose |
| --- | --- |
| [`README.md`](../README.md) | Setup + smoke commands |
| [`VERSIONS.md`](VERSIONS.md) | Frozen pins / lockfiles |
| [`FLOPS.md`](FLOPS.md) | FLOP estimate methodology |
| [`FORMAT_DIAGNOSIS.md`](FORMAT_DIAGNOSIS.md) | NESTful format root causes + ablations |
| [`SMOKE_REPORT.md`](SMOKE_REPORT.md) | Initial smoke pass/fail table |

---

## 1. Goals (Task A)

Build end-to-end infrastructure for:

1. **Ouro-1.4B inference** with fixed recurrent depth `d ∈ {1,2,3,4}`
2. **NESTful** official evaluation + a separate interactive tool-call adapter
3. **RAGEN Sokoban** episode rollout + official success flag (no RL)
4. **Unified JSONL logging** (observation/action/depth/latency/compute/…)
5. **Documented stubs** for later planner/executor and RL integration

Explicitly **out of scope:** RL training, adaptive early-exit controllers, fine-tuning.

---

## 2. Repository layout created

```
adaptive-latent-compute/
  alc/
    ouro/           # OuroEngine, FLOPs helpers, depth verification hooks
    nestful/        # official eval, interactive adapter, executor, stopping criteria
    sokoban/        # RAGEN Sokoban import + rollout (no verl)
    jsonlog/        # structured JSONL logger
    interfaces/     # planner/executor + RL stubs (unimplemented)
  configs/          # smoke_*.yaml, eval_*.yaml
  scripts/          # smoke_*, eval_*, diagnose_formats.py, bootstrap_vendors.sh
  docs/             # this report + methodology notes
  third_party/      # pinned upstream checkouts (not modified)
  requirements.txt / requirements.lock.txt
  environment.yml / environment.lock.yml
```

Initial git commit: `3683428` — *Add Task A infrastructure for Ouro, NESTful, and RAGEN Sokoban.*  
(NESTful format fixes after that commit are present in the working tree / later docs; push was blocked pending remote auth.)

---

## 3. Environment and reproducibility

### 3.1 System inspection

- Empty repo (git only) at start
- Python via Miniconda; created dedicated env `alc` with **Python 3.12**
- GPUs 0–1 occupied by unrelated vLLM; Task A smokes used **GPU 2**
- ~2 TB free under `/home`

### 3.2 Dependency pins

| Package | Version | Why |
| --- | --- | --- |
| `torch` | 2.6.0 | CUDA build used on this host |
| `transformers` | **4.57.1** | Ouro model card still says 4.54.1, but that window hits `UniversalTransformerCache.key_cache` AttributeError; HF discussion #14 verifies 4.57.1 |
| `numpy` | 1.26.4 | Compatible with `gym` / `gym_sokoban` |
| `gym` + `gym_sokoban` | 0.26.2 / 0.0.6 | RAGEN Sokoban dependency (with `setuptools<70`) |

Lockfiles: `requirements.lock.txt`, `environment.lock.yml`.  
Model revision: `ByteDance/Ouro-1.4B` @ `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`.

### 3.3 Vendor checkouts (unmodified)

| Vendor | Requested URL | What we used | Pin |
| --- | --- | --- | --- |
| NESTful | `IBM/NESTFUL` | **404** from this host → public fork `aaaallleen/NESTFUL` | `f67c8140…` |
| RAGEN | `Kakitan-saikou/RAGENRL` | empty/unrelated → official `mll-lab-nu/RAGEN` | `9d021fc7…` |

Bootstrap: `bash scripts/bootstrap_vendors.sh`. Vendor code is **not edited**; wrappers live under `alc/`.

RAGEN Sokoban is imported without installing the full verl/vLLM training stack (`alc/sokoban/ragen_import.py` loads modules without executing `ragen/__init__.py`, which would pull hydra/verl).

---

## 4. Ouro inference (`alc/ouro/`)

### 4.1 Interface

`OuroEngine`:

- Loads `ByteDance/Ouro-1.4B` with `trust_remote_code=True`
- Fixed depth via official config fields:
  - `config.total_ut_steps = d`
  - `config.early_exit_threshold = 1.0` (disable adaptive exit)
- Exposes greedy/deterministic generation settings and per-turn chat generation
- Optional: `stop_strings`, `stop_on_complete_json_array` (used by NESTful official)

### 4.2 Depth verification (not just latency)

Initial check: synchronized wall-clock latency increased with depth.

Strengthened check (`count_recurrent_passes` / `verify_depth_changes_compute`):

- Hook decoder-layer forwards and record the official `current_ut` kwarg from Ouro’s UT loop
- Confirm observed UT ids equal `{0, …, d−1}`
- Confirm layer-forward counts scale with depth

Measured on this host (instrumented short generate):

| depth | observed UT ids | layer forward calls |
| ---: | --- | ---: |
| 1 | `{0}` | 192 |
| 2 | `{0,1}` | 384 |
| 3 | `{0,1,2}` | 576 |
| 4 | `{0,1,2,3}` | 768 |

Result: `RECURRENT_COMPUTE_VERIFIED=True` and `DEPTH_VERIFIED=True`.

### 4.3 FLOPs logging

`alc/ouro/flops.py` logs analytical estimates:

\[
\mathrm{FLOPs} \approx 2 \cdot N \cdot (d / d_{\max}) \cdot T
\]

with `flops_kind=estimate` (no reliable CUDA FLOP counters on this GPU path). Details in `docs/FLOPS.md`.

---

## 5. NESTful integration

### 5.1 Two separate pipelines

| Pipeline | Module | Metric family | Scoring |
| --- | --- | --- | --- |
| **Official** | `alc/nestful/official_eval.py` | `nestful_official` | Unmodified upstream `scorer.py` (Hammer2.0-7b parser) |
| **Interactive** | `alc/nestful/interactive.py` | `nestful_interactive` | Separate success (final answer after tools); **not mixed** with official metrics |

Tool execution for interactive uses upstream `data_v2/executable_functions` via `alc/nestful/executor.py`.

### 5.2 Initial failures (why scores looked “broken”)

On first smokes with untuned Ouro-1.4B:

- Official parse rate **~0.33**: outputs were often valid-looking JSON lists that **never closed** (tool-call loops until `max_new_tokens`)
- Interactive: model emitted **`final_answer` on turn 0** (skipped tools), because prompts included full nested ICL sequences
- An attempted `stop_strings=[']']` fix was **wrong**: it stopped inside nested list args like `[1,2,3,4,5]`
- Upstream scorer could leave **`SIGALRM` armed**, later raising `TimeoutError` during unrelated generation

Near-zero task scores were therefore partly **format/protocol**, not only weak reasoning.

### 5.3 Official path fixes

Kept Hammer template + official scorer. Added Ouro-specific controls:

1. **Anti-loop / JSON-literal addendum** inside the Hammer prompt (before `[END OF QUERY]`)
2. **Assistant prefill `[`** so decoding continues inside a JSON array (prefill prepended to `generated_text` for scoring — constrained prompting, not post-hoc repair)
3. **`JsonArrayCompleteCriteria`** (`alc/nestful/stopping.py`): stop only when a **top-level** JSON array closes (checked every N tokens for speed)
4. Clear `SIGALRM` after scoring

Default gen: greedy, `max_new_tokens=320`, `repetition_penalty=1.0`, `stop_on_complete_json_array=True`.

### 5.4 Interactive path fixes

1. Removed full nested ICL sequences; use **format-only** single-object demos
2. First turn must be a tool call; `final_answer` before any successful tool → `protocol_error`
3. Extract first complete `{...}` via brace matching (ignore trailing chat leakage)
4. Require compact single-line JSON; forbid bare expressions like `2/3`

### 5.5 Measured format outcomes (n=10 unless noted)

| Setting | Official parse rate | Notes |
| --- | ---: | --- |
| Early smoke (d=2, n=3) | 0.33 | truncation loops |
| Final config **d=3** (n=10) | **0.90** | Hammer parse errors 1/10; win_rate 0.10 |
| Final smoke (d=3, n=3) | **1.00** (0 parse errors) | F1 intent 0.82; win_rate still 0 |
| d=1 | 0.00 | empty `[]` — unsupported for tool JSON |
| d=2 | 0.30–0.70 | loop truncation dominates |

| Setting | Interactive turn-0 tool rate |
| --- | ---: |
| Before | ~0 (all premature finals) |
| After, d=2 | **0.90** |
| After, d=3 | 0.70 |

**Recommendation:** official NESTful at **depth 3**. Depth 1 unsupported for tool JSON. Task success remains low without fine-tuning (expected).

Configs updated: `configs/smoke_nestful.yaml`, `configs/eval_nestful.yaml` → `depth: 3`.

Reproduce diagnostics:

```bash
PYTHONUNBUFFERED=1 python scripts/diagnose_formats.py --device cuda:2 --depth 2 --limit 10 --mode ablate
python scripts/smoke_nestful.py --config configs/smoke_nestful.yaml --device cuda:2
```

---

## 6. RAGEN Sokoban (`alc/sokoban/`)

### 6.1 What was built

- Load unmodified `SokobanEnv` / `SokobanEnvConfig` from pinned RAGEN
- Multi-turn rollout with RAGEN-style `<answer>Right \|\| Up</answer>` parsing
- Success = upstream `info["success"]` (`boxes_on_target == num_boxes`)
- Invalid / empty actions get RAGEN-style format penalty (−1)

### 6.2 Format note

Base Ouro often nests noisy `<answer>` tags. Parser prefers the last well-formed action block and accepts answer-only mode for smoke (`enable_think: false` in `configs/smoke_sokoban.yaml`).

After parser fix: valid-action turn rate **1.0** on the format diagnosis slice; episode success still ~0 for untuned Ouro (integration OK, competence not claimed).

Sokoban was **not modified** during the later NESTful format work.

---

## 7. Logging and future interfaces

### 7.1 JSONL schema (`alc/jsonlog/jsonl_logger.py`)

Each turn records at least: `benchmark`, `sample_id`, `turn`, `observation`, `action`, `tool_feedback`, `depth`, `generated_tokens`, `latency_s`, `reward`, `success`, `compute`, plus `metric_family` to keep official vs interactive metrics separate.

### 7.2 Stubs only (`alc/interfaces/`)

- `planner_executor.py` — Planner / Executor / loop ABC
- `rl.py` — DepthController, Trajectory, RolloutCollector, PolicyUpdater  

All raise `NotImplementedError` / Protocol stubs for Task B+.

---

## 8. Scripts and configs

| Script | Role |
| --- | --- |
| `scripts/smoke_ouro.py` | Depth + recurrent-compute verification |
| `scripts/smoke_nestful.py` | Official + interactive smoke |
| `scripts/smoke_sokoban.py` | Sokoban episodes |
| `scripts/diagnose_formats.py` | NESTful ablations / format gates |
| `scripts/eval_nestful.py` / `eval_sokoban.py` | Larger eval entrypoints |
| `scripts/bootstrap_vendors.sh` | Clone/pin third_party |

Smoke/eval YAMLs under `configs/`.

---

## 9. Smoke test summary (executed, not mocked)

| Test | Result |
| --- | --- |
| Ouro depth / UT hooks | **PASSED** — recurrent compute verified |
| NESTful official+interactive (after format fixes, d=3) | **PASSED e2e** — 0 parse errors on n=3 smoke; task win_rate still ~0 |
| Sokoban rollout | **PASSED e2e** — actions execute; success ~0 expected |

Artifacts: `outputs/smoke/` (gitignored JSONL), plus committed docs under `docs/`.

---

## 10. Known limitations / open items

1. **Push not completed** in-session (no Origin/`gh` auth); local commit `3683428` exists; NESTful format fixes may need a follow-up commit + push.
2. **Ouro-1.4B format validity is depth-dependent** — do not assume ≥90% at d=1/2/4; use d=3 for official NESTful.
3. **Task success** (NESTful win rate, Sokoban solve rate) remains low — infrastructure validates format/integration, not agent skill.
4. **FLOPs** are estimates, not hardware counters.
5. IBM NESTful upstream URL was unavailable; fork pin must be revisited if IBM republishes.
6. Full RAGEN RL / verl stack intentionally **not** installed.

---

## 11. How to reproduce from scratch

```bash
conda create -n alc python=3.12 -y && conda activate alc
cd /path/to/adaptive-latent-compute
pip install -r requirements.lock.txt
pip install -e .
bash scripts/bootstrap_vendors.sh

python scripts/smoke_ouro.py --device cuda:2
python scripts/smoke_nestful.py --device cuda:2
python scripts/smoke_sokoban.py --device cuda:2
PYTHONUNBUFFERED=1 python scripts/diagnose_formats.py --device cuda:2 --limit 10 --mode ablate
```

---

## 12. Bottom line

Task A delivered a working, pinned evaluation stack for Ouro fixed-depth inference, NESTful (official + interactive, metrics separated), and RAGEN Sokoban rollouts, with structured logging and RL/planner stubs. Recurrent depth was verified to change actual UT computation. NESTful format reliability was diagnosed and improved (especially official at **d=3**); remaining near-zero task scores reflect base-model limits, not missing wiring.
