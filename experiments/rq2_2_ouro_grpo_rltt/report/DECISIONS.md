# RQ2.2 decisions log (spec ↔ code ↔ paper)

Each entry records what differed, why it matters, and what was chosen. Spec =
`designs_to_do/RQ2.2_ouro_grpo_vs_rltt.md`. Paper = Williams, Tureci (+ Russakovsky in the
ICML version), *Prioritize the Process, Not Just the Outcome: Rewarding Latent Thought
Trajectories Improves Reasoning in Looped Language Models*, arXiv 2602.10520 (v1 Feb 2026,
v3 May 2026), ICML 2026 (PMLR 306); code at github.com/jonwill8/RLTT. The paper was read
on 2026-11-22: §3–4 equations from the v1/v3 HTML, the loss in `rltt_experiments/simple_trainer.py`
and `verl_rltt/rltt_algos.py`. The appendix ablation table and hyperparameter table were
read only through a summary, so re-check those numbers against the PDF before quoting them.

---

## D1. RLTT loop weights: exit-PDF is the main setting (decided by Akash, 2026-11-22)

- **Paper:** three normalised weightings (sum_t w_t = 1): exit-PDF w_t = p_exit(t|x) from Ouro's learned exit head,
  progressive w_t ~ t^alpha, uniform 1/T_max. **Its main setting is exit-PDF** ("We use exit-probability weighting for
  RLTT"). The appendix ablation (read through a summary, re-check before quoting) shows small differences.
- **Spec 3.2:** follow the paper; uniform main / w ~ k ablation only if the paper is not fully specified. The session
  brief first asked for uniform main + linear ablation.
- **Chosen:** `weights: exit_pdf` for both main RLTT runs (it is what the paper specifies, so the spec's fallback does not
  apply). `uniform` and `linear` (= the paper's progressive, alpha = 1) are Sokoban ablations.
- **How:** per action token, the PDF from the frozen gate at the position that predicts it, with the formula of
  `modeling_ouro.py`, **detached** (D5).
- **Limitations:** (1) the paper says the weights are "deterministic given the total loop count", which contradicts an
  input-dependent PDF; we use the per-token one. (2) The gate was trained in pretraining and is frozen; after SFT/RL its
  PDF may be mis-calibrated, and it moves during training because its input moves. If it puts most mass on one loop, RLTT
  becomes close to a single-loop loss. The mean weight of every loop is logged each step (`update/weight_loop{k}`) and
  must be checked in the smoke runs and reported. (3) GRPO and RLTT then also differ in effective per-token scale.

## D2. Policy-gradient form: PPO-clip per loop (spec) vs the paper's plain REINFORCE

- **Paper:** no importance ratio and no clipping. J = −E[(1/g) Σ_i (1/|y_i|) Σ_j Σ_t ω_t log P^(t)(y_ij) Â_i]
  + β KL. The verl code's docstring says "purely ON-POLICY with NO probability ratios".
- **Spec / brief:** PPO-clip per loop, with old = the detached per-loop log-prob (on-policy).
- **Chosen:** PPO-clip per loop, as the spec says. With the frozen shared config (1 PPO epoch,
  1 minibatch) the update is on-policy: r_k ≡ 1, clipping never activates, and the gradient is
  exactly the paper's −A Σ_k w_k ∇log π_k. This is unit-tested in
  `test_on_policy_gradient_equals_paper_reinforce`. If `ppo_epochs × num_minibatches > 1`, the trainer
  now stores per-loop old log-probs (`TurnSample.old_logprobs_per_loop`), so each loop gets its own ratio.

## D3. Loss normalisation: token-mean over the optimizer step (shared trainer), not the paper's per-sequence mean

- **Paper:** (1/g) Σ_i (1/|y_i|) Σ_j, i.e. a per-sequence token mean. The code disagrees with itself:
  `simple_trainer` uses per-sequence sums, verl uses a batch token-mean.
- **Chosen:** the shared trainer's token-mean over all action tokens in the step (RQ2.1 §4), for both GRPO
  and RLTT. Fairness requires the same normalisation as GRPO/RQ2.1. RLTT only changes the per-token term.

## D4. KL: k3 estimator on the final loop with the shared β, not the paper's β = 1e-3

- **Paper:** KL on the final loop P^(T_max) only, β = 1e-3. Eq. 7 is the full-distribution KL. The
  `simple_trainer` code uses a sampled log-ratio and appears to have the sign flipped.
- **Chosen:** k3 per-token estimate on loop 4 vs the SFT reference (adapter disabled), with β and the
  estimator from `configs/common/grpo_config.yaml`, identical to GRPO (spec §3.2). Unit-tested: with
  A = 0 the RLTT gradient equals GRPO's for every weighting.

## D5. Exit gate frozen; exit-PDF weights detached

- **Paper/code:** `simple_trainer` does not detach the exit PDF, so the gate (and, through it, the trunk)
  could receive gradient from the weights.
- **Spec §3.2:** "Keep Ouro's exit-gate head frozen".
- **Chosen:** the gate has no LoRA and no trainable parameters (checked in a test). With `exit_pdf` the
  weights are detached constants per token.

## D6. Other paper hyperparameters are NOT adopted

The paper uses lr 1e-6, a 32-prompt batch, 140 steps, grad clip 0.1, AdamW-8bit and 2048-token
completions. RQ2.2 uses `grpo_config.yaml` unchanged (fairness with RQ2.1, master plan §4). Only the
loss plug-in differs between the GRPO and RLTT runs.

## D7. Per-loop val readouts: teacher-forced scoring of the greedy val turns (both methods)

- **Spec §7:** "per-loop action accuracy during training (loop 1..4 readouts on val)", loop agreement,
  and a loop-collapse check. It doesn't say how to read a loop out.
- **Options:** (a) free-running greedy generation at depth k for every val state: true depth-k behaviour,
  but about 4× the val generation cost, and the post-RL depth sweep (§5, `eval_depths.py`) already does it;
  (b) teacher-forced readout of the action loop 4 actually took: one extra no-grad forward per val turn.
- **Chosen: (b)**, in `alc/rl/loop_readouts.py`, at every val (step 0 = SFT baseline), for GRPO and RLTT runs
  alike (`val_loop_readouts: true`). Logged to `val_log.jsonl` as `loop/*`:
  - `agree_loop{k}` (argmax of loop k = taken action at every action token: the spec's loop agreement) and
    `agree_tok_loop{k}`;
  - `logp_loop{k}` (mean log-prob of the taken action under loop k: the quantity RLTT trains directly);
  - `acc_loop{k}`, **Sokoban only**: loop k's argmax action, decoded and parsed like the env does, is on an
    optimal path (the solver's `optimal_actions` that the env stores in `info`; the env's strict `correct`).
    This is real per-loop action accuracy, and `acc_loop4` ≈ `per_turn_accuracy`;
  - `acc_lb_loop{k}`, all envs: agrees with the taken action and that action was correct. This is a lower
    bound, used for NESTful, where checking an arbitrary call needs the live executor state;
  - `hdelta_loop{k}` = ‖h^(k+1) − h^(k)‖/‖h^(k)‖ at action positions (loop-collapse check).
- **Caveat:** under teacher forcing, loop k's argmax at token i is conditioned on the taken tokens before i.
  For Sokoban (one short action word) this hardly matters. For NESTful, treat it as a readout, not as
  depth-k generation.

## D8. Post-RL scripts: choices the spec leaves open

- **`best_ouro` is chosen per env.** The adapters are trained per env (4 runs), so "argmax over {GRPO, RLTT}"
  is applied to each env separately. RQ3/RQ4 need one backbone per env under this choice. **Open decision for
  Akash** if a single checkpoint for both envs is wanted.
- **Val success** = the last greedy val row of each finished run; `ouro_sft` = the step-0 row of the same run
  (same episodes, same code). Unfinished runs are never eligible (status `provisional`).
- **Tie** = difference within the 95% CI of two independent proportions. Per-episode val outcomes are not
  logged, so a paired test is not possible; the unpaired interval is wider, so it declares more ties.
- **G4** is checked for either method (point estimate strictly above SFT; `g4_significant` is recorded separately).
- **RQ1's `build_oracle_labels.py` is not called for labels v2**: it overwrites RQ1's
  `oracle_nonmonotonic.json` / `rq1_nonmonotonic.csv` and edits `artifacts/registry.yaml`. `resweep_labels.py` uses the
  same rule and the same record format. It verifies that the state file has exactly the v1 state hashes.
- **Eval names:** every checkpoint label has its own result directory and is bound to one policy; `--limit` runs go
  to `eval_<split>_limitN`. Eval B appends in RQ1's script, so each (depth, env) cell has its own directory and a DONE marker.
- **Table A "episodes to 90%"** = first val at which success ≥ SFT + 0.9·(final − SFT); blank when the run did not
  improve over SFT (RQ2.1's collector uses 0.9·final there instead). Differs from RQ2.1, so align before comparing.
- **No pandas:** it is not in the env and `pip install pandas` would upgrade numpy 1.26.4 → 2.5.5 (pinned), so the
  analysis scripts are standard library + matplotlib. RQ2.1's analysis scripts need pandas and do not run in this env.


## D9. Batched Ouro rollouts are ON for every RQ2.2 run (GRPO and RLTT alike); bf16 everywhere

- **Why needed:** sequential Ouro rollouts are estimated at ~8 min per 128-episode step (handoff README).
- **Bug found:** Ouro's `UniversalTransformerCache` skips `Cache.__init__`, so HF builds decode-step masks for a
  key length of 1. Left-padded batches crash. Fix: `ouro_batched_cache_fix`, entered only around batched
  `generate` (model files and the sequential path unchanged; unit-tested on a tiny Ouro).
- **Check** (`scripts/check_batched_generation.py`, greedy, ouro_sft, d = 4; results/batched_generation_check*.json):

  | | Sokoban | NESTful |
  |---|---|---|
  | bf16, batched = sequential | 64/66 | 62/63 |
  | float32, the same states | 66/66 | 63/63 |
  | sequential -> batched time, bf16 | 54.9 s -> 15.9 s | 294.5 s -> 50.3 s |

  The requested criterion (token-for-token) **fails in bf16** (3 of 129 states) and holds in float32 on the same states.
  The top-1/top-2 margins at the three divergences are 0.125, 0.25 and 0.0 logits. Conclusion: bf16 rounding on
  near-ties. The bf16 sequential path itself differs from the float32 one on 3 of the 129 states.
- **Decision (Akash):** near-tie differences are acceptable; batching on in all RQ2.2 configs. `configs/common` is unchanged
  (`auto` = batched for Qwen, sequential for Ouro).
- **bf16, not float32,** for both RQ2.1 and RQ2.2: the shared config already says bf16, so both models use one precision.
  Float32 was only this diagnostic.
- **Limitations:** (1) greedy val can differ slightly between batched and sequential, so every val number that is compared,
  including the step-0 SFT row, must come from the batched path. (2) RQ1's harness (test Eval A/B) is sequential:
  val and test numbers are not interchangeable. (3) Only greedy actions of `ouro_sft` were compared, on 129 states from a
  few val episodes; sampled rollouts cannot be compared token for token. (4) Tokens are sampled with a cached batched
  forward and scored with an uncached one, so their probabilities differ slightly in bf16 (Qwen has the same gap).
- **Memory:** 28.9 GB peak with `rollout_batch_tokens: 32768` (batched check); at 65536 nvidia-smi showed ~70 GB.
  32768 in the RQ2.2 configs changes memory only.

## D10. Gradient probe samples one random micro-batch

`micro_batches` sorts by length, so probing the first one would only see the shortest turns. The probe uses a random
micro-batch (own RNG, every 5 steps). It is a sample of the step, not the full-step per-loop gradient, so use it for
relative shares across loops. Probe on/off updates agree to 1e-6 on a tiny CPU model (not bit-identical on the GPU).

## D11. RL checkpoint location and launcher

- `ckpt_root: rl` -> `<adapters>/rl/<run_id>`; `$ALC_RL_CKPT_ROOT` overrides; unset keeps `<outputs>/checkpoints`, so RQ2.1
  is unchanged. Group-readable; writing into the SFT adapters is refused.
- `launch_runs.py` is a dry run unless `--go`; it copies the code first, because editing configs under a running job broke
  one of the checks above. A crash before the first checkpoint (`save_every`) restarts that run from step 0.
- GPU-hours are summed from per-step and val times, because `summary.wall_clock_h` restarts when a run is resumed.

## D12. Validation replay and paired tests for the Sokoban report (2026-11-25)

- **What was missing:** the runs log validation totals, not per-board results, so D8's unpaired interval was the only option.
- **Done:** `scripts/val_trajectories.py` replays the 300 validation boards (greedy, batched, inference only) for the SFT and
  final RL checkpoints. All five replays give the logged number of solved boards (77, 97, 115, 125, 123).
- **Used for:** exact two-sided McNemar tests and Wald intervals on paired differences, failure types and trajectories in
  `report/rq2_sokoban/`. The D8 rule for "tie" and G4 is unchanged; the paired result is reported next to it.
- **Failure types** (first match): deadlock (exact solver: no solution), repeats (4+ identical moves in a row), circles
  (at most half of the visited positions are distinct), other. "Stuck" = the 4+ identical moves rule, regardless of the ending.
- **Caveat:** "stuck" was chosen after seeing the data; test boards were not used; p-values are not corrected.
- **Tools:** SVG figures are converted with `rsvg-convert` from a separate conda env `alc_svg`; env `alc` is unchanged.
