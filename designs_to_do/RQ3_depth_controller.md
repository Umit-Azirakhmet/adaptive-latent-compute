# RQ3 — Learning When to Think: Per-Turn Depth Controller

**Owner:** Akash
**Folder:** `experiments/rq3_depth_controller/` · **Report:** `report/` → `rq3_depth_controller_report.pdf`
**GPU:** A100 (spill λ runs onto RTX 3090 #2 once RQ1 is finished)
**Shared code you own:** `alc/controller/`. It fills the existing `alc/interfaces/rl.py` `DepthController` stub and uses `OuroEngine.set_depth()` (already exists) and `first_loop_state()` (Stage 0).
**Depends on:** `best_ouro` + `oracle_labels_v2` (RQ2.2 / Stage 4). **Fallback:** `ouro_sft` + `oracle_labels_v1` (RQ1). Also the RQ1 gate results (baseline curves) and the Ouro wrapper's `first_loop_state` and per-call `depth`.
**Feeds:** RQ4 (the same controller plus a role embedding)

---

## 1. Question and hypothesis

**RQ3:** Can an RL-trained per-turn depth controller improve task success under constrained inference compute?

**H3:** A controller trained on *task reward minus compute cost* gets a better success-vs-compute trade-off than fixed depth, Ouro's exit gate, or an uncertainty rule, and its chosen depths track the oracle depths.

**Refuted if:** the learned controller's success-vs-compute curve doesn't beat the fixed-depth and gate curves at matched compute.

---

## 2. Ground truth: what trains the controller?

**The main method needs no ground-truth depth labels.** The controller learns from the **reward**: did the task succeed, minus how much compute it used. It finds out by trial and error which turns are worth more depth.

The oracle labels from RQ1/Stage 4 are still used in three ways:

| Use | How |
|---|---|
| **Evaluation** | Rank correlation between the controller's chosen depth and the oracle depth on the same states: "did it learn which turns are hard?" |
| **Supervised baseline** | Train the same MLP to predict the oracle depth (plain classification), then compare it with the RL controller |
| **Warm start (only if RL collapses)** | Pre-train on the labels, then fine-tune with RL |

**Which labels:** `oracle_labels_v2` from `best_ouro` (option b). The labels must come from the **same backbone** the controller is used with, because a different model needs different depths. Fallback: `ouro_sft` + `oracle_labels_v1` (option a).

---

## 3. Controller design

```
Each turn t:
  1. Run ONE loop of the frozen Ouro over the context  → hidden states h^(1)
  2. x_t = [ mean-pool of h^(1) over the current observation's tokens   (2048)
             normalized remaining budget b_t                             (1)
             role embedding  (single-agent: one fixed role)              (16) ]
  3. π_ϕ(d | x_t) = softmax( W2 · ReLU( W1 · x_t ) )      d ∈ {1,2,3,4}
  4. Sample d_t (training) / take argmax or sample (eval: report both)
  5. Generate this turn's action at depth d_t (all tokens of the turn)
  6. b_{t+1} = b_t − d_t · n_t
```

| Item | Setting |
|---|---|
| Layers | Linear(2065 → 256) → ReLU → Linear(256 → 4) |
| Parameters | ~0.5M (tiny) |
| Input normalization | LayerNorm on the pooled hidden state |
| Backbone θ | **Frozen** (no LoRA updates in RQ3) |
| Budget b_t | Single-agent: optional. Set the episode budget = cost of running every turn at depth 4 (so it never binds), or omit it. It's used properly in RQ4. |

**Compute note:** the loop-1 pass in step 1 is real compute and counts in FLOPs. Optimization (if time): reuse it as loop 1 of the chosen depth.

---

## 4. Training objective

```
R(τ) = R_task(τ) − λ · C_compute(τ)
```
- `R_task`: the same task reward as RQ2 (Sokoban or NESTful table).
- `C_compute`: fraction of max-depth cost, from 0.25 (always d=1) to 1.0 (always d=4) (`01_common_setup.md` §8). It uses **generated** tokens, as in the proposal. Plots also show the **corrected** FLOPs (with prefill and the loop-1 pass) on a separate x-axis panel, so the savings aren't overstated.
- **λ sweep:** {0, 0.05, 0.1, 0.2, 0.4}, one run each. λ=0 shows what the controller does when compute is free (it should drift toward d=4). Larger λ forces savings.

**Update rule (GRPO-style REINFORCE on depth choices only):**
```
for each step:
  sample B tasks, run G episodes each with frozen θ and current π_ϕ
  A_j = (R_j − mean_group) / (std_group + 1e-6)
  loss = − mean_j [ A_j · Σ_t log π_ϕ(d_t | x_t) ]  −  η · mean entropy(π_ϕ)
  update ϕ only (Adam, lr ≈ 1e-4)
```
- The entropy bonus η starts at 0.01 and decays to 0. It prevents early collapse to "always 1" or "always 4".
- G = 8, B = 16, ~100–150 steps per λ (adjust after a pilot). Train on easy + medium; keep hard for the generalization test.
- **Caching:** θ is frozen, so store `h^(1)` features per state to speed up repeated evaluation.

---

## 5. Baselines (all on the same frozen backbone)

| Baseline | How it picks depth | Compute knob for curves |
|---|---|---|
| Fixed depth | Always d ∈ {1,2,3,4} | d |
| Ouro exit gate | Built-in learned exit, per token | `early_exit_threshold` ∈ {0.3,0.5,0.7,0.9} (reuse RQ1 runs if the backbone is the same, else re-run) |
| Uncertainty rule | Entropy of the loop-1 next-token distribution at the turn start → thresholds map it to d=1..4 | Thresholds tuned on val to hit several compute levels |
| **Supervised MLP** | Same architecture, trained with cross-entropy on oracle labels ("none" → 4) | Fixed: one point (optionally a prior-shift to trade compute) |
| **Oracle (upper bound)** | At each state, try d=1..4 and use the smallest correct one (checker) | Not deployable; one point |
| **RL controller (ours)** | §3–4 | λ |

---

## 6. Evaluation

**Main figure:** a **success-vs-compute curve** per environment (x = mean C_compute or FLOPs, y = test success). One curve each for fixed depth, gate and uncertainty, plus points for supervised, oracle and RL.

| Metric | Definition |
|---|---|
| Success at matched compute | Interpolate each curve at C = 0.5, 0.75 and compare |
| Compute at matched success | Compute needed to reach fixed-d=4 success (H3 target: ≥ 25–30% less, final threshold set after RQ1) |
| Pareto area | Area under the success-vs-compute curve |
| Depth–difficulty correlation | Spearman ρ between chosen d and oracle depth on the RQ1 reference-path states |
| Over-/under-thinking rate | % of turns with chosen d > oracle (wasted) or < oracle (too shallow) |
| Depth by turn type | Mean chosen d for Planning / Dependency / Routine / Recovery (should be higher on the first three non-routine types) |
| **Generalization** | Train on easy + medium, test on hard: does the controller raise depth on harder, unseen tasks? |
| Brain-alignment plot | Chosen depth vs (a) difficulty and (b) expected payoff. Expected-value-of-control predicts more effort where success is achievable but hard, and less when it's trivial or hopeless. |

---

## 7. Fallbacks and risks

| Risk | Fallback |
|---|---|
| Per-turn depth switching too slow or buggy | Re-prefill each turn (default). If still blocked: **per-episode depth** (the controller picks one d from the initial state; no Ouro changes needed) |
| Controller collapses to a constant | Entropy bonus, λ curriculum (start at 0, increase), supervised warm start |
| `best_ouro` / labels v2 not ready | Use `ouro_sft` + labels v1 |
| GPU time short | 3 λ values {0, 0.1, 0.3}; Sokoban only |

---

## 8. Folder contents

| Path | Contents |
|---|---|
| `configs/` | `rl_{env}_lam{λ}.yaml`, `supervised_{env}.yaml`, `uncertainty_{env}.yaml`, `oracle_{env}.yaml` |
| `scripts/` | `train_controller.py`, `train_supervised.py`, `eval_policies.py` (all depth policies, one harness), `cache_features.py` |
| `analysis/` | `make_figures.py`, `make_tables.py` |
| `results/` | `pareto_{env}.csv`, `depth_by_turn_type.csv`, `oracle_agreement.csv`, `generalization.csv`, `controller_rq3.pt` (hand-off to RQ4) |
| `outputs/rq3_depth_controller/` | raw rollouts, cached loop-1 features (gitignored) |

## 9. Report checklist (`rq3_depth_controller_report.pdf`)

| Item | File stem |
|---|---|
| Success vs compute, Sokoban / NESTful (all policies) | `rq3_pareto_sokoban`, `rq3_pareto_nestful` |
| Mean chosen depth by turn type per λ | `rq3_depth_by_turn_type` |
| Chosen vs oracle depth (confusion matrix) | `rq3_chosen_vs_oracle` |
| Generalization (train easy+medium → test hard) | `rq3_generalization` |
| Brain-alignment plot | `rq3_brain_alignment` |
| Controller training curves per λ | `rq3_training_curves` |
| Tables: matched compute; over-/under-thinking + Spearman ρ; compute used | `rq3_matched_compute`, `rq3_over_under_thinking`, `rq3_compute_used` |

The report also includes: the controller architecture, the objective, the λ table, which backbone and labels were used (b or fallback a), the dated run log, and deviations.

## 10. Deliverables

- [ ] `alc/controller/` (training + eval) with the role-embedding hook ready for RQ4
- [ ] Trained controllers for each λ (+ supervised MLP); `controller_rq3.pt` marked `ready` in the registry
- [ ] Compiled `rq3_depth_controller_report.pdf`
