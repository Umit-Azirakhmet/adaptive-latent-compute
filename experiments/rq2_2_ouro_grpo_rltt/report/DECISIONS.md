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

## D1. RLTT loop weights: uniform (main) + linear (ablation); paper's exit-PDF available as an option

- **Paper:** defines three normalised weightings (Σ_t ω_t = 1): exit-PDF ω_t = p_exit(t|x)
  from Ouro's learned exit head, progressive ω_t ∝ t^α, and uniform ω_t = 1/T_max.
  **The paper's main setting is exit-PDF** ("We use exit-probability weighting for RLTT").
  The appendix ablation (summary, not verbatim) shows small differences between the three
  (MATH-500 uniform 85.0 / progressive α=1 86.8 / exit 86.0; AIME24 36.7 / 30.0 / 33.3).
  The paper also says the weights are "deterministic given the total loop count", which
  contradicts the input-dependent exit PDF. The code's argparse default is `uniform`; its
  slurm launcher uses `exit_pdf`.
- **Spec §3.2:** follow the paper; if it isn't fully specified, use uniform as main and w ∝ k as ablation.
- **Session brief:** uniform main, linear ablation.
- **Chosen:** keep **uniform (main)** and **linear w_k = k/10 (ablation)**, as the brief says and as the
  configs already have. Reasons: the paper is internally inconsistent about the exit weights,
  its own ablation shows no clear winner, and uniform keeps the gate out of the update.
  `weights: exit_pdf` is implemented and unit-tested (per-token PDF from the frozen exit gate at the
  position that predicts each action token, same formula as `modeling_ouro.py`, detached) in case
  you want the paper's main setting as an extra ablation. **Open decision for Akash.**
- Linear w ∝ k is the paper's "progressive" with α = 1.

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

