# True Constrained Decoding (NESTful)

**Goal:** Token-level grammar/schema masking for NESTful outputs (syntax only — not gold tool sequences).  
**Model:** ByteDance/Ouro-1.4B · `transformers==4.57.1` · GPU 2  
**Artifact:** `outputs/smoke/constrained_compare.json` · script: `scripts/compare_constrained.py`

---

## Library choice & compatibility

| Candidate | Verdict |
| --- | --- |
| **`lm-format-enforcer==0.11.3`** (+ `pydantic>=2`) | **Selected.** Hooks via Transformers `prefix_allowed_tokens_fn` into existing `OuroEngine.generate()`; no model re-wrap; works with `trust_remote_code` Ouro. |
| Outlines (logits processors / `from_transformers`) | Compatible in principle; heavier API surface and easier to accidentally wrap away Ouro UT config. |
| vLLM structured decode | Out of scope (Task A uses HF generate; Ouro adaptive-exit notes discourage vLLM here). |

**Verified:** constrained `model.generate(..., prefix_allowed_tokens_fn=...)` on Ouro-1.4B produces `json.loads`-able tool-call arrays.

**Caveats fixed during integration:**

1. **Fresh enforcer per `generate()`** — TokenEnforcer caches prefix states; reusing one across samples breaks masking.
2. **`final_answer` schema** — empty `{}` → `Unsupported type None` inside lm-format-enforcer; use explicit `anyOf` of JSON types.
3. **Official path + CD** — skip assistant `[` prefill so the schema owns the opening bracket (unconstrained path keeps prefill).

---

## What is constrained (syntax only)

### NESTful official
JSON Schema: non-empty **array** of objects with `name` (string), `arguments` (object), `label` (string).  
Nested tool graphs = multiple array elements + `$var_k.field$` strings inside free-form arguments.  
**Does not** encode gold call order or argument values. Official Hammer2.0-7b scorer unchanged.

### NESTful interactive
Per-turn schema:
- Always: tool call with `name ∈ sample tool catalog`, free `arguments`, `label`.
- After ≥1 successful tool: `oneOf` tool call **or** `{final_answer: <any JSON>}`.
Protocol still rejects premature finals in the adapter when CD is off; with CD, turn-0 schema omits `final_answer`.

### Sokoban
**Skipped.** Gate at depth 2 on seeds `{15,22,40,1}`: **valid-action rate = 1.0**.  
Action-token CD is unnecessary; remaining failures are planning (wrong direction), not format.

---

## API / flags

```python
GenerationConfig(
    constrained_decoding=True,
    json_schema=...,  # required when enabled
)
```

Call sites:
- `run_official_inference(..., constrained_decoding=True|False)`
- `run_interactive_episode(..., constrained_decoding=True|False)`
- YAML: `constrained_decoding: false` in `configs/smoke_nestful.yaml` (default **off** for A/B)

Implementation: `alc/constrained/`, wired in `alc/ouro/inference.py` (does **not** change `total_ut_steps` / recurrent depth).

---

## Before / after (n=5 NESTful samples, depths 1–4, cuda:2)

### Official (local JSON-array parse rate + Hammer metrics)

| Depth | Mode | Parse rate | Hammer parse errs | F1 intent | Win rate | Mean lat (s) | Mean gen tok | Mean FLOPs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | unconstrained | 0.00 | 5/5 | 0.00 | 0.00 | 0.55 | 4.0 | 1.47e12 |
| 1 | **constrained** | **0.40** | **3/5** | 0.00 | 0.00 | 9.37 | 218.0 | 1.62e12 |
| 2 | unconstrained | 0.40 | 3/5 | 0.58 | 0.00 | 14.82 | 253.0 | 3.29e12 |
| 2 | constrained | 0.40 | 3/5 | 0.42 | 0.00 | 17.48 | 252.2 | 3.28e12 |
| 3 | unconstrained | 1.00 | 0/5 | 0.78 | 0.00 | 15.08 | 194.4 | 4.81e12 |
| 3 | constrained | 1.00 | 0/5 | 0.80 | 0.00 | 15.74 | 174.0 | 4.76e12 |
| 4 | unconstrained | 1.00 | 0/5 | 0.80 | 0.00 | 15.66 | 149.6 | 6.28e12 |
| 4 | constrained | 1.00 | 0/5 | 0.80 | 0.00 | 18.51 | 167.8 | 6.33e12 |

### Interactive

| Depth | Mode | Turn-0 tool rate | Parse-turn rate | Success | Mean lat (s) | Mean gen tok | Mean FLOPs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | unconstrained | 0.20 | 0.00 | 0.00 | 18.66 | 553.8 | 4.08e12 |
| 1 | **constrained** | **1.00** | **1.00** | 0.00 | 7.55 | 164.0 | 3.21e12 |
| 2 | unconstrained | 0.80 | 0.93 | 0.00 | 24.31 | 434.8 | 7.06e12 |
| 2 | constrained | **1.00** | **1.00** | 0.00 | 10.46 | 158.0 | 6.43e12 |
| 3 | unconstrained | 1.00 | 1.00 | 0.00 | 41.94 | 526.4 | 1.03e13 |
| 3 | constrained | 1.00 | 1.00 | 0.00 | 13.45 | 139.6 | 9.54e12 |
| 4 | unconstrained | 1.00 | 0.87 | 0.00 | 49.34 | 505.6 | 1.41e13 |
| 4 | constrained | 1.00 | **1.00** | 0.00 | 18.96 | 147.8 | 1.28e13 |

### Sokoban gate

| Metric | Value |
| --- | --- |
| Valid-action rate | **1.00** |
| Success rate (easy seeds) | 0.50 |
| Constrained decoding applied | **No** |

---

## Interpretation

- **CD helps most where format was weak:** depth **1** official parse 0→0.40; interactive turn-0 tool 0.2→1.0 and far fewer tokens/latency (stops garbage loops).
- At depths **3–4**, unconstrained official parse is already ~1.0; CD is roughly parity on parse/F1, slight latency overhead on official, **large latency/token savings** on interactive (forces compact single objects).
- **Task win rate stays ~0** — constraints enforce syntax, not correct tool plans (by design).
- Prefer **unconstrained + prompt/prefill** for official at d=3 when comparing to prior Task A baselines; enable **`constrained_decoding: true`** for interactive or low-depth format stress tests.

---

## Reproduce

```bash
pip install 'lm-format-enforcer>=0.10' 'pydantic>=2'
CUDA_VISIBLE_DEVICES=2 python -u scripts/compare_constrained.py \
  --device cuda:0 --depths 1,2,3,4 --limit 5 \
  --out outputs/smoke/constrained_compare.json
```
