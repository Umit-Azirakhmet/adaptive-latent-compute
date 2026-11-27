# RQ3 decisions log (spec ↔ code)

Spec = `designs_to_do/RQ3_depth_controller.md`. Handoff = `HANDOFF_RQ3_RQ4.md`. Each entry: what differed,
why, what was chosen. Decisions marked (Akash) were made by Akash on the date given.

## R1. Backbone and labels: option A, `ouro_sft` + `oracle_labels_v1` (Akash, 2026-11-25)
- Spec prefers `best_ouro` + labels v2. G4 passed in RQ2.2, so this is a deviation: A works on both envs,
  reuses RQ1's curves and needs no relabel (handoff §4).
- `outputs/rq1_depth_sweep/eval_b_states.jsonl` (from Umit) matches labels v1 exactly on `state_hash`
  (10,248 lines, 10,225 unique, 0 missing, 0 extra): `results/label_states_manifest.json`, written by
  `scripts/check_label_states.py`, records both sha256s.
- Labels v1 are the **test** split: used for evaluation only (Spearman ρ, over-/under-thinking, state-level
  harness), never to train or tune anything.

## R2. Val-split labels for the supervised baseline (Akash, 2026-11-25)
- Sokoban: batched scorer (`scripts/build_val_labels.py --env sokoban`), d = 1..4, greedy, bf16. Batched and
  sequential Ouro differ on near-ties (RQ2.2 D9: 2 of 66 Sokoban states), so val labels and test labels v1
  come from different decoding paths. Accepted: val labels are training data only.
- NESTful: sequential, through RQ1's unchanged `run_eval_b.py --split val` (separate `--out` / `--results-dir`).
- Labels are built by our own builder (RQ1's `build_oracle_labels.py` overwrites RQ1 files and the registry).

## R3. Backbone decoding in controller rollouts: greedy (Akash, 2026-11-25)
- Spec §4 doesn't say how the frozen backbone decodes during controller training. Greedy: given the depths,
  an episode is deterministic, so the group variance comes only from the controller's depth samples, and
  training matches the greedy evaluation.
- Consequence: a group whose 8 depth sequences all give the same reward is dropped (zero variance), as in RQ2.

## R4. Use of val (Akash, 2026-11-25)
- Val boards are split **by instance** (deterministic hash): ⅔ "fit" (supervised training, with an internal
  early-stopping fold), ⅓ "tune" (uncertainty cutpoints, supervised prior shift, λ/checkpoint selection).
  Test is touched only by the final harness.

## R5. One episode-level harness, batched, for every policy (Akash, 2026-11-25)
- Fixed depth and the exit gate are re-run in the RQ3 harness, so every curve in the main figure comes from
  one code path (batched, bf16). RQ1's sequential Eval A numbers are only a cross-check column (D9).
- The engine's exit hook records realized loops for batch row 0 only (`OuroEngine._exit_hook`). The harness
  uses its own batch-aware hook (`alc/controller/gate_hook.py`); the engine is unchanged.

## R6. Budget input in single-agent RQ3: constant 1.0
- Spec §3 allows omitting it. The input slot is kept (2065-d input) so RQ4 can feed b_t/B; RQ3 feeds 1.0.

## R7. Pooled span = last user message (not the env's `obs_text`)
- Spec §3: "mean-pool of h^(1) over the current observation's tokens". RQ1's saved states rebuild contexts with
  `obs_text` = the whole last user message; the live Sokoban env sets `obs_text` = the grid only (no legend /
  "actions left"). Mixing both would make cached evaluation features differ from training features.
- Chosen: always pool over the last user message (`alc.controller.features.controller_obs_text`). For Sokoban
  that is "Current state:" + grid + legend + actions left; for NESTful it is the latest tool output / question.

## R8. Harness choices the spec leaves open
- **Two tiers.** State level = the RQ1 Eval B test states, scored from RQ1's per-state rows (`rq1_turns.jsonl`,
  sequential, one greedy answer per state and depth: the same answers behind labels v1; 0 disagreements checked
  on every run). Episode level = real test episodes, batched (R5). The main figure uses episodes; the state level
  gives ρ, over-/under-thinking and depth by turn type on the labelled states.
- **C_compute** is token-weighted over generated tokens (01 §8), also at state level. NESTful's oracle therefore
  shows 0.794, not the handoff's 0.777 (an unweighted mean over states).
- **Gate at state level** uses RQ1's realized mean loops per turn as its depth, so ρ and over-/under-thinking for
  the gate compare a fractional depth with the integer oracle depth.
- **Online oracle (episode level):** generate at d = 1..4, keep the smallest depth whose action passes the strict
  checker; if none passes, use d = 4's action (`oracle_none` logged). Its search cost is in `flops_search`, not in
  `flops_total` / C_compute (upper bound, not deployable).
- **Over-/under-thinking** are computed on states with an oracle depth; states labelled `none` are reported by
  their mean chosen depth (any depth is wrong there; lower is better).
- **Bootstrap:** state-level CIs resample whole instances (states of one episode are correlated); episode CIs
  resample episodes.

## R9. Supervised baseline details
- Same network as the RL controller (2065 → 256 → 4, LayerNorm on the pooled state), budget input 1, role 0.
- Trained on val `fit` instances, early stopping on `fit_es` (lowest CE; Adam lr 1e-3, weight decay 1e-4,
  batch 256, patience 20). Two runs: `none` → 4 (spec) and `none` dropped (handoff §3.4).
- Prior shift for the compute knob: argmax(logits − β·d). The β grid is reported on the val `tune` instances; test
  evaluation uses the β values chosen there, never on test.
- Uncertainty rule: cutpoints are entropy quantiles on the `tune` states giving a two-level depth mix with mean
  depth m ∈ {1.5, 2, 2.5, 3, 3.5} (higher entropy → deeper). Tuned for compute level, not for accuracy.

## R10. RQ3 scripts import RQ1's `run_eval_b.py` helpers
- RQ2.2 ran RQ1 as subprocesses ("study folders never import each other"). RQ3 imports `rebuild_context`,
  `prompt_hash`, `parse_action`, `checker_state` and the state builders from `run_eval_b.py`, so prompts, parsing
  and the checker are byte-identical to RQ1's. These helpers write nothing; RQ1's folders are never written.
  NESTful val scoring runs RQ1's script unchanged, with its outputs redirected to `outputs/rq3_depth_controller/`.

## R11. Val states identical to test states are excluded from the val labels (2026-11-25)
- The val state set (`build_val_labels.py states`, RQ1's builder, CPU, 6 min 23 s): 9,009 lines, 8,985 unique
  hashes; Sokoban 900 boards (6,869 reference + 874 recovery states), NESTful 186 instances (966 + 300).
- 41 val state hashes are also test (labels v1) hashes, all easy Sokoban: RAGEN generates some identical 6×6
  boards under val and test seeds (e.g. `sokoban-easy-100232` = `sokoban-easy-200183`), so the prompts are
  byte-identical. These states are dropped from the val labels (count in `oracle_labels_val_meta.json`), so the
  supervised MLP never trains on a test prompt. Episode-level val/test boards are not changed (frozen splits).

## R12. RL controller training details
- Rollouts: B = 16 tasks × G = 8 episodes; the 8 episodes of a group differ only in the sampled depths (R3).
  log π is recomputed with gradient from the stored controller input; loss averaged over kept episodes.
- Entropy bonus η: 0.01 → 0 linearly over the run; Adam lr 1e-4, grad clip 1.0 (spec §4). Not taken from
  `configs/common/grpo_config.yaml`, which configures backbone RL and is unchanged.
- Training instances: Sokoban train seeds, easy only for the first 30% of steps, then easy/medium 50/50 (no hard:
  spec §4 generalization test). NESTful: bucket 2, then 2/3 at 60/40 (4+ held out).
- In-training validation: argmax depths on 32 val `tune` instances per difficulty (including hard / 4+) every 10
  steps; used to pick λ and checkpoints (R4).
- Not implemented yet (spec §7 fallbacks, only if the pilot shows collapse): λ curriculum, supervised warm start
  (`init:` in the config already loads a controller checkpoint).

## R13. GPU memory: generation batch cap 16384 tokens, NESTful scoring waits for headroom (2026-11-25)
- With the pipeline's two lanes on one A100, the λ = 0 pilot (48 GB at `max_batch_tokens` 32768) and sequential
  NESTful val scoring (~33 GB peak on long prompts) ran out of memory (`nes_val_d3`, attempt 1, 22:29).
- From then on: `max_batch_tokens` 16384 for RL rollouts (`rl_base.yaml`) and the episode harness. This changes
  only how rows are chunked into generate() calls (memory), not which episodes run; bf16 near-ties can differ
  (D9). **The λ = 0 pilot ran with 32768, the λ = 0.1 pilot and later runs with 16384.**
- NESTful val scoring waits for 36 GB free GPU memory before starting and runs with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Each attempt resumes from the states already scored.

## R14. Loop-1 reuse (spec §3 "Optimization"), and sampled validation (2026-11-26)
- Without reuse, the controller's loop-1 feature pass costs about one full depth-1 pass over the prompt
  (~1.9 TFLOPs per Sokoban test state; ~20% of an episode's FLOPs in the GPU check), which cancels its FLOPs savings.
- `alc/controller/reuse.py`: loop 1 over the prompt (minus its last token) fills Ouro's cache slots 0..L−1 and gives
  the features; loops 2..d continue from the loop-1 states with Ouro's own layers; `generate` then processes the last
  prompt token and decodes at depth d. Prompt FLOPs are d·T, so `flops_ctrl` = 0. Model files are unchanged.
- Tested on a tiny model: identical tokens to plain batched generation at d = 1..4 (left padding, mixed depths in one
  batch), first-step logits within 1e-4 of a full forward, pooled features equal to the separate pass.
- On by default for the controller MLP (`reuse_loop1: true`; `--no-reuse-loop1` in eval_policies). The uncertainty
  rule needs the loop-1 next-token entropy, which this path does not compute, so it keeps the separate pass.
- The pilots (2026-11-25) ran **without** reuse.
- In-training validation now runs argmax **and** sampled depths (`val/` and `val_s/`, fixed seed): at λ = 0.1 the
  pilot's argmax stayed at d = 4 while sampling used a mean depth of 3.2.

## R15. Sokoban RL sweep: λ ∈ {0.1, 0.3}, 50 steps, concurrent (Akash, 2026-11-26)
- Spec §4: λ ∈ {0, 0.05, 0.1, 0.2, 0.4} (fallback {0, 0.1, 0.3}), 100-150 steps. Chosen: λ ∈ {0.1, 0.3} (λ = 0's
  behaviour, collapse to d = 4, is taken from the pilot), **50 steps**, validation every 10 steps (argmax + sampled),
  lr 1e-4, B = 16, G = 8, loop-1 reuse on. With 50 steps the curriculum's easy-only phase is steps 0-14.
- **Sequential, not concurrent:** started as two concurrent runs (13:16); each held ~40 GB (the reuse path keeps the
  full chunk's loop-1 cache while generating), and λ = 0.1 ran out of memory after 1.4 min. Both were stopped before
  any checkpoint and restarted one after the other (λ = 0.1, then 0.3) in one lane of `run_pipeline.py --set sweep_sokoban`.

## R16. Sokoban only for RQ3 and RQ4 (Akash, 2026-11-26)
- Spec §7 fallback ("GPU time short: ... Sokoban only"). NESTful is not trained or evaluated at episode level in RQ3,
  and RQ4 runs on Sokoban (the RQ4 spec preferred NESTful if only one environment fits; this choice is the opposite,
  for time). What already exists for NESTful stays reported as such: val labels, test-state baselines, supervised MLP
  and uncertainty rule (state level only).

## R17. Fix for the sweep's collapse: per-turn credit + best checkpoint by validation (2026-11-26)
- **Observed (R15 sweep):** both λ = 0.1 and 0.3 went d4 → always-d3 (steps 10-20) → mostly d=1 (steps 40-50); val
  argmax success 32.3% → 5.2% (λ 0.1) / 4.2% (λ 0.3). λ = 0.3 at step 30 was a per-state mix: 24.0% at C 0.528 on val.
- **Diagnosis:** the episode advantage multiplies Σ_t log π(d_t): an episode that used d=1 on harmless turns and still
  succeeded raises d=1 on every turn, including those where it breaks the episode.
- **Fix (`advantage: turn_rtg`):** A_t from the return-to-go G_t = Σ_{k≥t} (r_k − λ·c_k) (Sokoban reward split per turn,
  c_k = the turn's share of C_compute; G_0 = the episode reward), normalised over the group's episodes that reached turn
  t. Same lr (1e-4), entropy schedule, B, G, λ = 0.3, 50 steps, so the credit rule is the only change.
- **Toy check (CPU, `test_turn_credit_keeps_depth_where_it_matters` + a scratch comparison):** 2 turns, success iff
  turn-0 depth ≥ 3, turn-1 depth only costs compute, λ = 0.3, 150 steps: episode credit leaked d=1 into turn 0
  (p = 0.07); per-turn credit kept turn 0 at d=3 (p ≈ 1.0). **Neither learned to cut turn-1 depth** in 150 steps (the
  solve bonus in turn 1's return is noise for its depth choice). So the fix targets the collapse, not per-turn savings.
- **Best checkpoint:** each validation (steps ≥ 1) scores argmax success − λ·C_compute; the best is saved as
  `ckpt/best.pt` and copied to `results/controllers/<run_id>_best.pt`. The untrained step-0 policy is excluded.
- Selection on 96 val `tune` boards, reported on the 900 test boards.

## R18. The per-turn-credit rerun collapsed faster; cause and a corrected rule (not yet run) (2026-11-26)
- **Result:** `rerun_sokoban_lam0.3_rtg` (R17) reached 51% d=1 by step 9 and 80% by step 19; val at step 10: argmax
  1.0% success at C 0.27. The sweep's episode-level credit took ~40 steps to collapse.
- **Cause (checked on the rerun's own rollouts, steps 1-10, approx. G_t with solve bonus, move cost and compute
  cost):** the median within-group std of G_t falls from 0.068 at turn 0 to 0.0056 at turn 9, and the share of
  (group, turn) cells that still contain a solved episode falls from 54% to 4%. Normalising each cell by its own std
  turned the tiny compute-cost gaps of late, all-failing turns into unit-size advantages (~12× the weight of turn 0),
  almost all of them "be cheaper"; the shared network spread d=1 to every turn.
- **The R17 toy missed it:** its episodes always had 2 turns. A 4-turn toy with variable length (scratch) did not
  collapse under either rule either, so toys are not evidence here; the rollout statistics above are.
- **Corrected rule:** `turn_adv_scale: episode` divides every turn of a group by the std of the group's episode
  rewards (G_0) instead of the cell's own std (unit test `test_episode_scale_keeps_late_cost_only_advantages_small`).
  Implemented and tested on CPU only; **not run** (Akash decides).
- The best checkpoint of the rerun is its step-10 one (the first validation), already collapsed; its test evaluation
  in the chain is kept for completeness, not as a candidate.

## R19. Overnight chain 2026-11-26/27 (Akash asked to keep the GPU busy)
- `run_pipeline.py --set night`, started by `watchdog.py --set night --after next` when the evening chain is done:
  (1) supervised MLP (`none`→4, `none` dropped; argmax, β = 0) on the 900 test boards; (2) the R18 rule
  (`turn_rtg` + `turn_adv_scale: episode`), λ = 0.3; (3) λ = 0.3, episode credit, **seed 1** (does the sweep's step-30
  result reproduce?); (4) λ = 0.2, episode credit. 50 steps each, val every 10, best checkpoint by val score, then
  its test evaluation (argmax + sampled). Same settings as R15 otherwise; one GPU job at a time.

## R20. Outcome of the overnight chain (2026-11-27, test = 900 Sokoban boards, argmax unless noted)
- Supervised MLP: `none`→4 26.7% at C 0.666 (80 TFLOPs/episode); `none` dropped 20.3% at C 0.503 (61).
- R18 corrected per-turn rule: collapsed by step 30 like the others; best checkpoint (step 20) = always-d3, 29.8% at C 0.746.
- λ = 0.3, seed 1: d3 plateau then d2/d1 drift; best (step 20) = always-d3, 29.6% at C 0.749. **The seed-0 step-30
  result (24.3% at C 0.534) did not reproduce.**
- λ = 0.2: best = step 10, 28.6% [25.7, 31.2] at C 0.693, 75 TFLOPs/episode; per-turn-type depth planning 3.77 >
  dependency 2.92 > routine 2.79 > recovery 2.33. Above the fixed-depth line at matched C_compute (≈24.0% at 0.69).
- Every run collapses toward cheap depths by step 20-40 regardless of the credit rule; useful controllers exist only
  as early/mid checkpoints selected on val. Report them as such (single seed, val-selected checkpoint).
