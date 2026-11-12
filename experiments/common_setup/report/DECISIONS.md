# Stage 0–1 decisions, deviations and checklist

Owner: Akash · Branch: `stage0-common-setup` · Spec: `designs_to_do/01_common_setup.md` §11

## Checklist (01_common_setup §11, in build order)

- [x] Phase 1: verify existing code → `VERIFY.md`
- [x] G0: interfaces written in `alc/interfaces/` (policy, env, checker, trainer, logging)
- [ ] Fix FLOPs + unit test; fix array stopper, config merge; thread-safe tool timeouts; housekeeping
- [ ] Extend logging schema (`TurnRecord` + `EpisodeRecord`)
- [ ] Sokoban difficulty levels, solver library, frozen splits; NESTful splits + executable-subset count
- [ ] `OuroEngine`: gate mode, `logprobs(per_loop)`, `first_loop_state`, depth-switch unit test
- [ ] `QwenEngine`
- [ ] Checker, reference paths, perturbed states, turn labeler
- [ ] SFT data builders + SFT script → `ouro_sft`, `qwen_sft`
- [ ] G1 evaluation (val, greedy)
- [ ] Common-setup report + README

## Decisions and deviations

Each entry: **what** · **why** · **what I chose**.

### D0. Spec folder name
- **What:** the task text says `design_to_do/`; the folder in the repo is `designs_to_do/` (untracked on `main`). The master plan says the plan files live in `docs/plans/`.
- **Why it matters:** other docs link to the plans.
- **Chosen:** committed `designs_to_do/` as-is on this branch (no copy, to avoid two diverging versions). Moving it to `docs/plans/` is a one-line `git mv` the team can do later.

### D1. `generate` signature vs master plan §4
- **What:** §4 writes `generate(context, depth=None, gen_cfg)`. Every existing caller uses `generate(prompt, gen_config=...)`.
- **Chosen:** `generate(context, gen_config=None, *, depth=None)` — same arguments, `depth` keyword-only so no existing call breaks. `depth` applies to that call only (the engine's default depth is restored). Callers should always pass both by keyword.

### D2. Contexts and actions
- **Chosen:** a `Context` = chat messages *or* raw text, plus an assistant `prefill` that is part of the prompt. The *action* is only what the model emits after the prefill. `logprobs` tokenizes prompt and action separately and concatenates the ids, which is exactly how generation sees them; RL code should pass the generated `raw_ids` rather than re-tokenized text.
- `Environment.step(action_text)` takes the text without the prefill; the env re-attaches its own prefill when parsing.
- Added `logprobs_batch` (right-padded single forward) and `estimate_flops` to the policy protocol: the trainer needs batched scoring, and FLOPs depend on the loaded weights.
