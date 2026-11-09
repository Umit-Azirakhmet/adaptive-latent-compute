# Action-format diagnosis (NESTful + Sokoban)

Infrastructure smoke tests can pass end-to-end with near-zero task scores.
Before full evaluation, confirm the model emits the expected action schemas.

## Expected formats

### NESTful official (oneshot)

Upstream Hammer2.0-7b / JSON-list schema:

```json
[
  {"name": "divide", "arguments": {"arg_0": 25, "arg_1": 100}, "label": "$var_1"},
  {"name": "multiply", "arguments": {"arg_0": "$var_1.result$", "arg_1": 80}, "label": "$var_2"}
]
```

Scorer: unmodified `third_party/NESTFUL/src/scorer.py` with parser model name `Hammer2.0-7b`.

### NESTful interactive (adapted)

Exactly one JSON object per turn:

- Tool call: `{"name": "...", "arguments": {...}, "label": "$var_k"}`
- Finish: `{"final_answer": <value>}` only after tools have been used

Metrics are `metric_family=nestful_interactive` and must stay separate from official scores.

### RAGEN Sokoban

Preferred (with think):

```text
<think>...</think><answer>Right || Up</answer>
```

Accepted fallback: a clean `<answer>Right || Up</answer>` whose tokens are in `{Up,Down,Left,Right}`.

Success metric: env `info["success"]` (`boxes_on_target == num_boxes`).

## Smoke findings (Ouro-1.4B base)

### Initial smoke (pre-mitigation)

| Surface | Observed behavior | Impact |
| --- | --- | --- |
| NESTful official | JSON list schema often correct but **truncated** at `max_new_tokens` → invalid JSON | Parser errors / win_rate 0 |
| NESTful interactive | Model emits **`final_answer` on turn 0** without tool calls | Never exercises executor |
| Sokoban | Nested/noisy `<answer>` prose | Invalid turns get −1 |

### After mitigations (`scripts/diagnose_formats.py`, depth=2, n=3)

| Surface | Metric | Value | Verdict |
| --- | --- | --- | --- |
| NESTful official | valid JSON-list parse rate | 0.33 (1/3); 2 likely truncated even at 1024 tokens | **Not ready** — still truncating / looping tool calls |
| NESTful interactive | tool-use rate before final | 0.33; premature_final=2 | **Improved but weak** — protocol enforcement helps |
| Sokoban | valid-action turn rate | **1.0** (9/9); 18 actions executed | **Format OK for smoke** |

Artifact: `outputs/smoke/format_diagnosis.json`. `ready_for_full_eval=false`.

## Pre-eval checklist

1. Run `python scripts/diagnose_formats.py --device cuda:2`
2. Require official NESTful parse rate ≥ threshold on a small held-out slice
3. Require interactive episodes to issue ≥1 tool call before `final_answer`
4. Require Sokoban valid-action rate ≥ threshold (non-empty mapped ids)
5. Only then scale `configs/eval_*.yaml`
