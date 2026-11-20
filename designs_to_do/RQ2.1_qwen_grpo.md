# RQ2.1 — Dense Baseline: Qwen3-1.7B + GRPO

**Owner:** Vlad
**Folder:** `experiments/rq2_1_qwen_grpo/` · **Report:** `report/` → `rq2_1_qwen_grpo_report.pdf`
**GPU:** RTX 3090 #1 (24 GB: bf16 + LoRA + gradient checkpointing)
**Shared code you own:** `alc/rl/` (trainer, `losses/grpo.py`). Build it in week 1 against the master plan §4 interface, in parallel with Stage 0.
**Depends on:** `01_common_setup.md`; `qwen_sft` (Stage 1); GRPO trainer (Stage 0c, also built by Vlad)
**Feeds:** RQ2.2 (validated trainer and shared hyperparameters), the dense-vs-looped comparison in the final report

---

## 1. Purpose

1. Train the **dense baseline** with GRPO so the looped model (RQ2.2) has a fair comparison.
2. **Validate the shared GRPO trainer** on a standard model before Ouro's GPU-heavy runs (Gate G2).
3. Fix the **hyperparameters** that RQ2.2 copies exactly.

**Part of RQ2:** how does loop-aware RL compare with conventional GRPO, including against similarly sized dense Transformers?

---

## 2. Training data (task instances, not labels)

In RL the model **makes its own training data** by attempting tasks. We only supply task instances.

| Env | Source | Training pool | Curriculum |
|---|---|---|---|
| Sokoban | Generated from train seeds | Unlimited | Steps 0–30%: easy only → 30–70%: easy + medium → 70–100%: easy + medium + hard (40/40/20) |
| NESTful | Train split (70%) | Fixed set, sampled with replacement | Steps 0–30%: 2-call only → then mix 2/3/4+ by natural frequency |

- **One run per environment** (Sokoban run, NESTful run). Don't mix environments in one run; it keeps things simpler to debug.
- **Validation:** fixed val instances, evaluated every 25 steps (greedy).

---

## 3. Reward design

Episode reward = sum of the components below. **RQ2.2 uses exactly the same rewards.** There's no compute penalty in RQ2: depth is fixed, and RQ2 is only about the training method.

### Sokoban

| Component | Value |
|---|---|
| Puzzle solved | **+1.0** |
| A box newly placed on a target | +0.1 (−0.1 if a box is pushed off a target) |
| Each move | −0.01 |
| Invalid / unparseable action | −0.1 |

### NESTful

These values match the existing `alc/nestful/interactive.py` protocol, plus partial credit.

| Component | Value |
|---|---|
| Final answer correct (executed, `answers_match`) | **+1.0** |
| Final answer wrong | 0 |
| Each correct call (matches gold, §6 of common setup) | +0.2 / (number of gold calls). Partial credit capped at +0.2 total |
| Tool error or parse error | −0.1 |
| `final_answer` before any successful tool call (protocol error) | −0.2 |
| Episode ends without `final_answer` (max turns) | 0 (no extra penalty) |

**Reward range** is roughly [−0.5, 1.2]. The main signal is task success, and the shaping terms are small so they can't dominate. Log each component separately.

---

## 4. GRPO procedure

```
for each training step:
  1. sample B tasks from the curriculum
  2. for each task, run G full episodes with the current policy (temperature 1.0)
  3. compute each episode's reward R_j
  4. advantage A_j = (R_j − mean(R_group)) / (std(R_group) + 1e-6)
  5. drop groups where all G rewards are identical (zero variance → no signal); log the % dropped
  6. every action token in episode j gets advantage A_j
  7. loss = clipped policy-gradient (PPO-style ratio, clip ε) on ACTION tokens only
            + β · KL(policy || reference = qwen_sft)
  8. update LoRA weights
```

- **Masking:** only tokens the model generated (actions) get gradients. Prompts, observations and tool outputs are masked.
- **Advantage granularity:** episode-level (the same advantage for every turn in the episode). Turn-level credit is out of scope.
- **Loss normalization:** average over all action tokens in the batch (token-level mean), to avoid a bias toward short episodes.

### Starting hyperparameters (tune only in the pilot, then freeze and share with Akash)

| Setting | Value |
|---|---|
| Group size G | 8 |
| Tasks per step B | 16 (→ 128 episodes/step) |
| Training steps | 200 (adjust to the GPU budget after the pilot) |
| LoRA | r=16, α=32, all attention + MLP projections (continued from the SFT adapter, or merged SFT + new adapter; pick one and document it) |
| Learning rate | 1e-5, constant with 10-step warm-up |
| Clip ε | 0.2 |
| KL β | 0.02 (try 0 in the pilot if learning is too slow) |
| PPO epochs per batch | 1 |
| Temperature (rollouts) | 1.0 |
| Max turns / tokens | as in `01_common_setup.md` |

**Rollout budget** (the matched quantity for RQ2.2) = steps × B × G episodes. Report wall-clock time as well.

---

## 5. Pilot run (Gate G2)

- Easy Sokoban only, 50 steps, G=8, B=8.
- **Pass:** training reward and val success rise clearly above `qwen_sft`.
- **Common failures to check:** loss masking wrong (gradients on observations), advantages all ≈ 0 (rewards too sparse; add shaping or easier tasks), entropy collapse within a few steps (lower lr, raise KL β).
- **Tool timeouts:** the existing NESTful executor uses `SIGALRM`, which only works in the main thread. If rollouts run in parallel workers, use the thread-safe timeout from Stage 0.
- When it passes, **freeze the hyperparameters** and tell Akash the trainer is ready.

---

## 6. Experiments

| Run | Env | Seeds |
|---|---|---|
| Qwen GRPO | Sokoban | 1 (3 if the GPU allows) |
| Qwen GRPO | NESTful | 1 (3 if the GPU allows) |

**Evaluate the final checkpoint** on the **test** set with the same harness as RQ1 (Evaluation A full episodes, plus Evaluation B per-turn by turn type), so it fits straight into the RQ1/RQ2.2 tables.

---

## 7. What to log and report

| Metric | Why |
|---|---|
| Val success / win rate vs training step | Learning curve (sample efficiency) |
| Episodes needed to reach 90% of final success | Sample-efficiency number |
| Reward mean and variance per step | Stability |
| Policy entropy, gradient norm, KL to the reference | Stability / collapse warning |
| % zero-variance groups | How much signal GRPO actually has |
| Echo-trap rate (repeated actions) | RAGEN's multi-turn collapse signature |
| Test success, per-turn accuracy by turn type | Final comparison with Ouro |
| FLOPs, tokens, latency per episode | Compute comparison (Qwen has no depth, so FLOPs only) |

---

**Fair comparison with Ouro:** RQ2.1 and RQ2.2 run on different GPUs, so matching is on **rollout count** (steps × B × G), not wall-clock. Report GPU-hours separately.

---

## 8. Folder contents

| Path | Contents |
|---|---|
| `configs/` | `pilot_sokoban_easy.yaml`, `grpo_sokoban.yaml`, `grpo_nestful.yaml` (all import `configs/common/grpo_config.yaml`) |
| `scripts/` | `run_grpo.py`, `eval_checkpoint.py` (calls the RQ1-style evaluation on the test split) |
| `analysis/` | `make_figures.py`, `make_tables.py` |
| `results/` | `train_curves.csv`, `test_summary.csv`, `stability_summary.csv` |
| `outputs/rq2_1_qwen_grpo/` | raw rollouts / W&B exports (gitignored); checkpoints go to `outputs/checkpoints/` |

## 9. Report checklist (`rq2_1_qwen_grpo_report.pdf`)

| Item | File stem |
|---|---|
| Val success vs step and vs episodes seen | `rq21_learning_curves` |
| Reward mean/var, entropy, grad norm, KL (separate panels) | `rq21_stability` |
| % zero-variance groups over training | `rq21_zero_var_groups` |
| Per-turn accuracy by turn type, SFT vs GRPO | `rq21_turn_type_after_rl` |
| Test results SFT vs GRPO | `rq21_test_results` (table) |
| Training compute used | `rq21_compute_used` (table) |

The report also includes: the full hyperparameter table (final values), the reward table, the pilot outcome (G2), the dated run log, and deviations.

## 10. Deliverables

- [ ] `alc/rl/` trainer with the pluggable-loss interface → Akash (by ~Nov 19)
- [ ] Frozen `configs/common/grpo_config.yaml` after the pilot → Akash, marked `ready` in the registry
- [ ] `qwen_sft` (Stage 1), `qwen_grpo_sokoban`, `qwen_grpo_nestful` checkpoints, registered
- [ ] Compiled `rq2_1_qwen_grpo_report.pdf`
