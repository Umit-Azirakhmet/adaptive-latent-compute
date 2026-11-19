# Stage 0–1 decisions, deviations and checklist

Owner: Akash · Branch: `stage0-common-setup` · Spec: `designs_to_do/01_common_setup.md` §11

## Checklist (01_common_setup §11, in build order)

- [x] Phase 1: verify existing code → `VERIFY.md`
- [x] G0: interfaces written in `alc/interfaces/` (policy, env, checker, trainer, logging)
- [x] Fix FLOPs + unit test; fix array stopper, config merge; thread-safe tool timeouts; housekeeping
- [x] Extend logging schema (`TurnRecord` + `EpisodeRecord`)
- [x] Sokoban difficulty levels, solver library, frozen splits; NESTful splits + executable-subset count
- [x] `OuroEngine`: gate mode, `logprobs(per_loop)`, `first_loop_state`, depth-switch unit test
- [x] `QwenEngine` (`alc/qwen/`; depth ignored, per_loop / first_loop_state raise)
- [x] Checker, reference paths, perturbed states, turn labeler
- [x] SFT data builders + SFT script → `ouro_sft`, `qwen_sft`
- [x] G1 evaluation (val, greedy) — PASSED (D19)
- [x] Common-setup report + README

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

### D9. Sokoban levels and seed filtering
- **What:** §3.1 asks to tune `search_depth`/max turns so the BFS-optimal solution fits, and to filter unsolvable puzzles.
- **Measured** (val/test seeds, exact solver): easy optimal length mean 3.27 (max 10), medium 8.62 (max kept 15), hard 11.05 (max kept 20). With the spec values, only 11/500 medium-val and 12/500 hard-val seeds exceed the cap, so **the spec values are kept unchanged** and over-long instances are filtered (cap = max turns, i.e. one action per turn).
- **Also filtered:** seeds where RAGEN's generator fails and re-seeds with `hash(str(seed))` (randomized per process, so the puzzle differs between runs): medium val 11, hard val 3, none on easy. Detected by a `SokobanEnv` subclass that notices the recursive `reset` (vendor file untouched).
- Kept: easy 500/1000, medium 478/967, hard 485/975 (val/test). Built twice in separate processes: identical.
- Instances with optimal length = max turns stay in: solvable, but only by a perfect policy.

### D10. Turn-type priority when several rules match
- **Chosen:** recovery > planning > dependency > routine (`alc/turns/labeler.py`). NESTful final-answer turns are *routine* if the answer equals an earlier tool output (direct copy), else *dependency*. Sokoban "push next to a wall/corner" is exposed as `push_near_wall` metadata, not a separate type.

### D11. NESTful executable subset
- **Definition:** all gold tools single-output **and** the gold sequence executes without error/timeout **and** the executed final value `answers_match` the gold answer (otherwise the expert itself cannot win). Result: 1858/1861 executable (all tools are single-output in `data_v2`; 3 final mismatches, 0 errors/timeouts). Buckets 2/3/4+: 606/407/845. There are no 1-call instances.
- **Splits:** 70/10/20 per bucket, fixed seed. Val 2-call = 61 instances — this is the G1 NESTful set, so G1 NESTful numbers have wide CIs (±~12 pp).

### D12. OuroEngine extensions — semantics and numerics
- **Gate mode:** `set_depth(4, exit_threshold=t)`; sets the `OuroForCausalLM.early_exit_threshold` attribute the forward actually reads (config alone is ignored). A forward hook recomputes the model's own exit rule for the last position and logs the realized loop per generated token (`InferenceResult.realized_loops`). `logprobs` refuses gate mode (RL and SFT are gate-off).
- **`logprobs(per_loop=True)`:** uses the post-norm hidden state of every loop (Ouro applies the final norm inside each loop, so "norm + LM head after each loop" = `lm_head(hidden_states_list[k])`). Verified bit-identical to HF's own `forward(exit_at_step=k)` under the same attention mask (atol 1e-4). It never uses `labels=` (that path mixes loops by the gate PDF).
- **bf16 numerics:** masked vs unmasked SDPA (and padded batches) differ by up to ~0.2–0.3 nats on low-probability tokens in bf16; identical in fp32. **For RL:** compute old and new log-probs the same way (same `logprobs_batch` path), not old log-probs from generation scores.
- **`first_loop_state`:** runs one loop (loop 1 doesn't depend on later loops; verified equal at engine depth 1 and 4), mean-pools the post-norm loop-1 state over the tokens of `Context.obs_text` (last occurrence; the Sokoban grid), returns `[2048]` float32 on the engine device.
- **Depth switching:** the KV cache is created per `generate` call with `24 × total_ut_steps` slots and the history is re-encoded each turn. Test: switching 2→4 mid-episode (and bouncing through 1) gives the same tokens, realized loops and log-probs as a fresh d=4 engine.

### D13. NESTful correctness = next gold call, label-agnostic
- **Chosen:** the expected action is gold call `matched` (calls already reproduced); wrong/failed calls don't advance it. Arguments are compared per name after resolving references on each side (model refs → model's executed results; gold refs → gold replay), so variable *labels* are not compared. Ties to `answers_match` for numbers (recursive for lists/dicts; int vs float compared numerically). A valid alternative call order counts as wrong (strict gold match, as specified).
- **Perturbation (recovery):** gold call k with one argument perturbed (int ±1–3, float ×{0.5,1.5,2}+1, reference → another earlier reference, string + "x", list truncated), accepted only if it errors or its output differs from gold; the bad call reuses the gold label. Sokoban: a valid non-optimal move that keeps the puzzle solvable within the turns left.
- **New env wrappers** (`alc/sokoban/env.py`, `alc/nestful/env.py`) reuse the Task A prompt builders unchanged; the NESTful env uses 128 new tokens (§4.2; Task A default was 192) and stops at the first complete JSON object.

### D14. NESTful tool execution + `answers_match` fixes found while building SFT data
- **Tool modules must be re-executed per call.** Some tools seed a module-level RNG (`random.seed(42)` at import); the sandbox first cached modules, which made a second call return different values. Now matches the Task A/upstream behaviour (fresh module per call); regression test added. The frozen splits were rebuilt with the fix and are **identical**.
- **`answers_match`** (our code, `alc/nestful/interactive.py`): exactly equal floats in scientific notation failed (`str(3.6e-06)` → rounding to 19 "decimals" changed the value), and numpy outputs raised `ValueError`. Added an exact-equality short-circuit and numpy-safe comparison. This can only turn false negatives into matches. Executable subset unchanged (1858).

### D15. SFT data details
- **One example per turn** (context re-encoded exactly as at inference). Multi-turn packing would not match the inference prompts (the "Actions left this episode" line appears only in the current user turn).
- Target = text after the prefill + `<|im_end|>` (so the model learns to end its turn). Sokoban: `Up</answer><|im_end|>` (5 tokens); NESTful: compact JSON (max 94 tokens Ouro / 93 Qwen, under the 128 cap).
- Expert picks uniformly among optimal Sokoban moves (a fixed tie-break would teach a direction bias). NESTful targets use key order name/arguments/label (system-prompt demos).
- Recovery: 142/1000 Sokoban trajectories (14.2%; 8 of the 150 picked had no legal non-optimal, still-solvable move) and 185/1301 NESTful sequences (14.2%). Mistake turns are in the history only, never a target.
- 47 NESTful examples longer than 4096 tokens under **either** tokenizer are dropped from **both** models (keeps data identical). Tokens per epoch: Ouro 16,471,582, Qwen 15,062,722.

### D16. SFT training details
- Steps are counted in examples (16 per step, 833 steps for 13,316 examples), identical for both models; micro-batches are regrouped by length *within* a step (token budget 16,384) — the step's token-mean loss is unchanged (dry-run losses identical to 3 decimals), ~17% faster. A 32k budget was slower.
- Warmup 3% then cosine to 0; AdamW (β 0.9/0.999, wd 0); grad clip 1.0; LoRA dropout 0.05 (not in the spec; standard); adapters in fp32 over bf16 weights; gradient checkpointing (non-reentrant).
- **Qwen is trained on the A100 too** (spec: 3090 #1), because only the A100 is on this host; same code and config, so the comparison is unaffected.

### D17. Non-JSON tool feedback crashed interactive NESTful prompts (found during base G1)
- **What:** some executable NESTful functions return `bytes`; `build_interactive_messages` used plain
  `json.dumps(feedback)` and raised `TypeError`, killing the base G1 runs at `ouro_base` NESTful d=3 and
  `qwen_base` NESTful (the Sokoban results and `ouro_base` NESTful d=1/2 had already completed and are unaffected).
- **Chosen:** `alc/nestful/interactive.py::_dumps`, i.e. `json.dumps(..., default=_json_default)`
  (bytes → UTF-8 with backslash escapes, numpy → list, set → sorted list, else `str`). Output is byte-identical for
  JSON-native values, so SFT prompts (built from gold replays) are unchanged. Test: `tests/test_interactive_feedback.py`.
- The failed conditions were re-run after the fix (`outputs/common_setup/g1_*_base_rerun.log`).

### D18. Qwen3-1.7B-Base never learns to emit `<|im_end|>` under LoRA (open issue)
- **What:** Qwen's SFT loss plateaus at ~0.50 nats/action token vs ~0.065 for Ouro (last-50-step means).
  Per-token diagnosis on 64 training examples (post-SFT): Qwen's CE on `<|im_end|>` is **7.74 nats** (every
  example ends with it); its other action tokens are close to Ouro's (e.g. NESTful 0.39 incl. im_end vs Ouro 0.06).
  Qwen3-*Base* was never trained on the ChatML turn-end token, its (tied) embedding row is effectively untrained,
  and LoRA on attention/MLP projections cannot move it enough. Ouro's `<|im_end|>` loss is low.
- **Impact on G1: none** — generation stops on `</answer>` (Sokoban) and the complete-JSON-object stopper
  (NESTful), so Qwen's actions are valid (100 % valid format). **Impact on RL:** `logprobs()` of an action that
  includes `<|im_end|>` carries a ≈ −7.7 constant for Qwen; fine for ratios of the same token but distorts
  sequence-level log-probs/KL if compared across models.
- **Chosen (for now):** keep the adapter (G1 passes); flag in the registry. **Proposed fix** (not applied, needs a
  2 h re-train): add `trainable_token_indices={"embed_tokens": [<|im_end|> id]}` (peft 0.17) for Qwen, or exclude the
  turn-end token from RL log-probs for both models. Decision left to Vlad (trainer owner).

### D19. G1 result: PASSED (val split, greedy, full val sets: 500 Sokoban-easy seeds, 61 NESTful 2-call)
- Ouro-SFT d=4: Sokoban-easy **66.8 %** [62.8, 70.8], NESTful-2 **75.4 %** [63.9, 85.2];
  Qwen-SFT: **52.8 %** [48.4, 57.0] and **73.8 %** [62.3, 83.6]. Both far above the 5–10 % bar. Test split untouched.
- Ouro d=1 fails after SFT (0 % on both, Sokoban valid format 0.2 %): SFT trained only at d=4 (spec), and Ouro's
  first loop does not produce a usable format. Not a G1 criterion; relevant for RQ1/RQ3 (d=1 is not a viable exit).
- Latency is reported from a separate clean pass (idle GPU, first 50 val instances per condition,
  `results/g1_latency/`) because the full evals ran concurrently with SFT training and with each other.

### D20. Run bookkeeping
- The VSCode session dropped overnight; the session-owned SFT chain died with it after Ouro finished (Qwen at step 31).
  `scripts/overnight_pipeline.sh` (detached) re-ran Qwen SFT from scratch; the partial run was discarded.
- `ALC_CARD.json.git_commit` is read when the adapter is saved (`0598e36` for both). Ouro's training process started at 22:41 at `c0412b9`; `git diff c0412b9 0598e36` is empty for
  `alc/sft`, `alc/ouro`, `alc/qwen`, `alc/engine_base.py`, `alc/interfaces`, `run_sft.py` and `configs/common/sft.yaml`,
  so the recorded commit reproduces the training code.

### D21. Sokoban constrained decoding (RQ1 secondary view)
- **What:** Stage 0 left Sokoban unconstrained (valid-action rate already high at $d\ge2$). RQ1 §3 needs a constrained secondary view on both envs.
- **Chosen:** `alc.constrained.schemas.sokoban_action_schema` + `RegexParser(r"(Up|Down|Left|Right)")` in the enforcer when `_alc_kind=sokoban_action`. NESTful schemas unchanged. Backward compatible.

### D22. RQ1 Eval B prompt rebuild
- **Chosen:** replay helpers live in `experiments/rq1_depth_sweep/scripts/run_eval_b.py` (no new frozen `alc` API). Prompts rebuilt via `build_messages` / `build_interactive_messages`; `prompt_hash` asserted per state.

### D23. RQ1 scope cuts (user)
- Branch stays `rq1-fixed-depth` (no rename). No vLLM. No preflight / run_manifest / overnight harness. Bootstrap = G1 (`n=2000`). Deviations listed in `experiments/rq1_depth_sweep/results/deviations.yaml`.

### D24. JSONL crash on NESTful tool results with tuple keys (RQ1 Eval A)
- **What:** Eval A at `ouro_d3` NESTful died with `TypeError: keys must be str… not tuple` inside `JSONLLogger.log` → `json.dumps(TurnRecord.to_dict())`. Some `executable_functions` return dicts whose keys are tuples; `default=` only rewrites values.
- **Chosen:** `sanitize_for_json` / `dumps_record` in `alc/jsonlog/jsonl_logger.py` (stringify unsafe keys); same key sanitize in `alc/nestful/interactive.py::_dumps` for prompts. Metrics unchanged. `run_eval_a.py --skip-existing` / `--resume-missing` resume from complete `eval_a_*.json` cells.
