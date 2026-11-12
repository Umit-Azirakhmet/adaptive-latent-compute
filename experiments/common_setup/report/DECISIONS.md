# Stage 0–1 decisions, deviations and checklist

Owner: Akash · Branch: `stage0-common-setup` · Spec: `designs_to_do/01_common_setup.md` §11

## Checklist (01_common_setup §11, in build order)

- [x] Phase 1: verify existing code → `VERIFY.md`
- [x] G0: interfaces written in `alc/interfaces/` (policy, env, checker, trainer, logging)
- [x] Fix FLOPs + unit test; fix array stopper, config merge; thread-safe tool timeouts; housekeeping
- [x] Extend logging schema (`TurnRecord` + `EpisodeRecord`)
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

### D3. FLOPs parameter split
- **What:** §8 says P_block = "shared block" (Ouro) / "all non-embedding params" (Qwen) and adds a separate P_head term. Qwen ties its head to the embeddings, so "all non-embedding" would count the head twice.
- **Chosen:** for both models P_block = decoder layers + final norm, P_head = `lm_head` weight (counted once even when tied). Ouro's exit gate (2,049 params) is excluded. Counts are read from the loaded weights (`alc.ouro.flops.count_params`); constants in `flops.py` are the measured values for offline use. Unit test: `flops(d=4) = 4 × flops(d=1)` on the block term (the head term is depth-independent by the formula).
- **Gate mode:** the HF gate does not skip loops (VERIFY §4.3). FLOPs use the *executed* loops (`executed_depth`); C_compute uses the *realized* (selected) loops, which is what the proposal's metric intends. Both are logged.

### D4. JSON-array stopper and official `generated_text`
- **What:** besides the trailing-text bug, the stopper never saw the `[` prefill (VERIFY §4.1), so it never fired.
- **Chosen:** stopper scans `prefill + generated`, stops at the first closed top-level array. Because it checks every 4 tokens it can overshoot by ≤3 tokens, so the official path stores `generated_text` cut at the first top-level array (what a perfect stop yields) and keeps `generated_text_raw`. This is a stop rule, not output repair: nothing inside the array is changed. Official numbers from Task A are therefore not strictly comparable to Stage 0 numbers (shorter generations, possibly different parse outcomes when junk followed `]`).

### D5. Stop on `<|im_end|>` and on the first complete JSON object
- **What:** generation only stopped at `<|endoftext|>`, so chat turns ran to the token cap (VERIFY §4.2).
- **Chosen:** `GenerationConfig.stop_on_turn_end=True` (default) adds `<|im_end|>` to `eos_token_id`; NESTful interactive also stops at the first closed top-level `{...}`. Regression check on the smoke (same 3 samples, d=3): identical actions/feedback in all 16 turns, generated tokens 32–68 per turn instead of 192. Sokoban smoke turn actions identical to the Phase 1 baseline (17/17). The depth-verification probe now disables turn-end stops and forces a fixed token count so its layer counts stay comparable (192/384/576/768 re-confirmed).

### D6. Thread-safe tool timeouts
- **Chosen:** a pool of persistent worker subprocesses (`python -m alc.nestful._tool_worker`, pickle frames over pipes, `select` timeout). A timed-out worker is killed and replaced. Not `multiprocessing` (spawn re-imports the caller's `__main__`), not threads (a runaway tool can't be killed). Tool stdout is redirected so it can't corrupt the protocol. The *official* upstream scorer still uses its own `SIGALRM` internally (vendor code, main thread only); it is only used for single-threaded official eval.

### D7. Vendor trees stay byte-identical
- Vendor imports run with `sys.dont_write_bytecode` (the NESTful repo tracks a `.pyc` that Python otherwise rewrites).

### D8. Housekeeping
- Deleted `requirements.lock.txt.tmp`. `configs/eval_sokoban.yaml` now sweeps `depths: [1,2,3,4]` (script supports a list). All `cuda:2` defaults removed (device from `paths.yaml`); `model_id: null` means the local Ouro path. `.gitignore` now allows `experiments/**/results/**` and `artifacts/`. `docs/TASK_A_WORK_REPORT.md` has a status banner listing what is outdated; `docs/FLOPS.md` rewritten.
