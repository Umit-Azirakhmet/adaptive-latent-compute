# NESTful format diagnosis (Ouro-1.4B)

Sokoban / Ouro recurrent-depth verification are unchanged. This document covers
**NESTful official** and **NESTful interactive** format reliability only.

## Root causes (before fixes)

| Path | Symptom | Cause |
| --- | --- | --- |
| Official | parse rate ~0.33 | Model emits endless tool-call loops until `max_new_tokens`, so JSON arrays never close (`truncated`) |
| Official | early nonsense stops | `stop_strings=[']']` fires inside nested list arguments (e.g. `[1,2,3,4,5]`) — **unsafe** |
| Official (d≥3) | prose instead of JSON | Higher recurrent depth shifts Ouro into CoT (“Okay, let's see…”) |
| Official | invalid JSON numbers | Bare expressions like `2/3` or `23 * 5` inside arguments |
| Interactive | premature `final_answer` | Full nested ICL sequences taught oneshot answering without tools |
| Interactive | false parse failures | Trailing chat leakage after a valid object; `rfind('}')` / pretty-print truncation |
| Infra bug | `TimeoutError` mid-generate | Upstream NESTful scorer leaves `SIGALRM` armed on some paths |

## Applied fixes (no silent output repair)

### Official (`alc/nestful/official_eval.py`)

1. Keep upstream Hammer2.0-7b template + scorer (parser model name unchanged).
2. Add Ouro anti-loop / JSON-literal constraints before `[END OF QUERY]`.
3. Assistant **prefill** `[` so decoding continues inside a JSON array (prefill is prepended to `generated_text` for scoring).
4. `stop_on_complete_json_array=True` (brace-aware StoppingCriteria; **not** char-stop on `]`).
5. Clear `SIGALRM` after calling the upstream scorer.

Default gen (`DEFAULT_OFFICIAL_GEN`): `max_new_tokens=320`, greedy, `repetition_penalty=1.0`, JSON-array stopping.

### Interactive (`alc/nestful/interactive.py`)

1. Remove full nested ICL sequences; use format-only single-object demos.
2. First-turn instruction: “emit ONLY your first tool call”.
3. Reject `final_answer` before any successful tool call (`protocol_error`).
4. Extract the first complete `{...}` via brace matching (drops trailing `user\n...` leakage without repairing truncated JSON).
5. Require compact single-line JSON; forbid bare arithmetic expressions.

## Controlled comparisons (same 10 samples, `cuda:2`)

### Official ablations at d=2 (pre-prefill series)

| Config | Parse rate | Notes |
| --- | --- | --- |
| baseline | 0.60 | loops → truncate |
| char_stop `]` | 0.40 | **unsafe** nested-`]` stops |
| anti_loop only | 0.70 | best among early set |
| anti_loop + JSON-array stop | 0.70 | same; stop helps only when `]` eventually appears |

### Official prefill × depth (final prompt+gen)

| Depth | Prefill `[` | Parse rate | Dominant failures |
| ---: | --- | ---: | --- |
| 1 | no/yes | **0.00** | empty `[]` (capacity limit) |
| 2 | no/yes | 0.70 | truncation loops |
| 3 | no → yes | 0.60 → **0.80** | prose without prefill; expressions |
| 4 | no → yes | 0.50 → 0.70 | prose without prefill |

### Official final config retest (anti-loop + literals + prefill + JSON-array stop)

| Depth | Parse rate | Hammer parse errors | Win rate |
| ---: | ---: | ---: | ---: |
| 2 | 0.30 | 7/10 | 0.00 |
| **3** | **0.90** | **1/10** | **0.10** |

Artifact: `outputs/smoke/nestful_format/final_d2_d3.json`.

Remaining d=3 failure mode: invalid JSON argument literals / delimiter errors on hard samples (e.g. fractions). Remaining d=2 failure mode: non-terminating tool loops.

### Interactive (after prompt rewrite)

| Depth | Turn-0 tool-call rate | Tool-use rate (exec ok) | Success | Premature finals |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0 | 0.0 | 0.0 | 0 |
| 2 | **0.9** | 0.4 | 0.0 | 0 |
| 3 | 0.7 | 0.7 | 0.0 | 0 |
| 4 | 0.6 | 0.6 | 0.0 | 1 |

Artifact: `outputs/smoke/nestful_format/prefill_compare/prefill_compare.json`.

## Success criteria vs Ouro-1.4B limitation

Target: ≥90% valid formatting without sacrificing correctness.

| Path | Best observed | Meets 90%? |
| --- | ---: | --- |
| Official (d=3, final config) | **0.90** parse rate | **Yes** (on n=10) |
| Official (d=2) | 0.30–0.70 | No — loop truncation |
| Official (d=1) | 0.00 | No — empty arrays |
| Interactive turn-0 tool format (d=2) | **0.90** | **Yes** |
| Task success (official win / interactive) | ≤0.10 | Expected for untuned 1.4B |

**Recommendation:** run official NESTful at **depth 3** with the final config. Treat depth 1 as unsupported for tool JSON. Do not claim ≥90% at all depths.

## Reproduce

```bash
conda activate alc
# Ablations + interactive + notes
PYTHONUNBUFFERED=1 python scripts/diagnose_formats.py \
  --device cuda:2 --depth 2 --limit 10 --mode ablate

# Prefer depth 3 for official smoke
python scripts/smoke_nestful.py --config configs/smoke_nestful.yaml --device cuda:2
```

## Files touched

- `alc/nestful/official_eval.py` — prompts, prefill, defaults, SIGALRM cleanup
- `alc/nestful/interactive.py` — protocol / prompts
- `alc/nestful/format_utils.py` — parse checks (no repair)
- `alc/nestful/stopping.py` — JSON-array complete criteria
- `alc/ouro/inference.py` — wire `stop_strings` / `stop_on_complete_json_array` only
- `scripts/diagnose_formats.py` — controlled comparisons
- `configs/smoke_nestful.yaml` — aligned defaults
