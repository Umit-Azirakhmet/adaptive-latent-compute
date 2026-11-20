# RQ2.2 — Looped Model: Ouro-1.4B + GRPO vs RLTT

**Owner:** Akash
**Folder:** `experiments/rq2_2_ouro_grpo_rltt/` · **Report:** `report/` → `rq2_2_ouro_grpo_rltt_report.pdf`
**GPU:** A100 (depth-4 rollouts are the heaviest jobs in the project)
**Shared code you own:** `alc/rl/losses/rltt.py`; the `OuroEngine.logprobs(per_loop=True)` extension
**Depends on:** `01_common_setup.md`; `ouro_sft` (Stage 1); Vlad's GRPO trainer + `grpo_config.yaml` (RQ2.1, Gate G2); Ouro wrapper with per-loop log-probs (Stage 0d)
**Feeds:** best Ouro checkpoint → RQ1 re-sweep (labels v2) → RQ3 and RQ4

---

## 1. Question and hypothesis

**RQ2:** How does loop-aware RL credit assignment compare with conventional GRPO on a looped model, and how do both compare with a dense model trained the same way?

**H2:** RLTT (credit to every loop) learns faster and more stably than standard GRPO (credit only through the final loop) in multi-turn agent tasks.

**Refuted if:** RLTT and GRPO reach the same success with similar stability and sample efficiency.

---

## 2. What's identical to RQ2.1 (fairness)

| Item | Same as RQ2.1? |
|---|---|
| Trainer code | ✅ Vlad's trainer |
| Task instances, curriculum, splits | ✅ |
| Rewards (all components and values) | ✅ |
| Hyperparameters (`grpo_config.yaml`) | ✅ |
| Rollout budget (steps × B × G) | ✅ matched |
| SFT starting point recipe | ✅ (`ouro_sft` from the same SFT data) |
| Evaluation harness | ✅ |

**Only differences:** the model (Ouro at depth 4, gate off), and in the RLTT run, the loss plug-in.

---

## 3. The two methods

Rollouts are **always generated at depth 4** with the gate off, so the action is sampled from loop 4's output.

### 3.1 Standard GRPO (Ouro)

- Log-probs of the action tokens are computed from the **final loop (loop 4)** only.
- The loss is the same clipped policy-gradient + KL as RQ2.1.
- Loops 1–3 get gradient only indirectly (through loop 4's computation), with no direct signal about whether their intermediate prediction was good.

### 3.2 RLTT (Rewarding Latent Thought Trajectories)

- Apply the final norm + LM head to the hidden state after **each loop k = 1..4**, giving a per-loop distribution π_k over the next token.
- Compute the clipped policy-gradient loss **separately for each loop's log-probs** with the **same episode advantage A_j**, then combine:

```
L_RLTT = Σ_k  w_k · L_GRPO( log π_k(action tokens) )     k = 1..4
```

- **Weights w_k:** follow the RLTT paper's weighting (Williams et al., 2026). If it isn't fully specified, use **uniform** (w_k = 1/4) as the main setting and **increasing** (w_k ∝ k) as an ablation.
- **Old log-probs for the ratio:** store per-loop log-probs at rollout time (`per_loop=True`) so each loop has its own importance ratio.
- **KL term:** compute it on the final loop only (same as GRPO), so the regularization is identical across methods.

**Why this should help:** Ouro was pretrained with a loss at every loop, so intermediate loops already produce meaningful predictions. RLTT keeps the RL signal reaching all of them instead of only the last.

**Implementation note:** LoRA sits on the shared block, so all loops share one adapter. RLTT changes how gradients reach that adapter, not which parameters train. Keep Ouro's exit-gate head **frozen**.

---

## 4. Runs

| Run | Method | Env | Seeds |
|---|---|---|---|
| Ouro GRPO | Standard GRPO | Sokoban | 1 (3 if GPU allows) |
| Ouro GRPO | Standard GRPO | NESTful | 1 (3 if GPU allows) |
| Ouro RLTT | RLTT, uniform w | Sokoban | 1 (3 if GPU allows) |
| Ouro RLTT | RLTT, uniform w | NESTful | 1 (3 if GPU allows) |
| *(ablation, if time)* | RLTT, w ∝ k | Sokoban | 1 |

**Order:** Sokoban first (cheaper, short actions). Start NESTful once Sokoban shows a trend.

**GPU warning:** generating at depth 4 costs roughly 4× a single pass per token, so Ouro rollouts are the slowest jobs in the project. If the budget is tight, cut steps for **both** methods equally and keep the rollout budgets matched.

---

## 5. Post-training evaluation

For each trained Ouro checkpoint:

1. **Test set at depth 4** (training depth), Evaluations A + B from RQ1 → the headline comparison with Qwen GRPO and with each other.
2. **Test set at depths 1, 2, 3** (gate off) + gate thresholds → **did RL change the depth curve?** Hypothesis: RLTT also improves shallow depths, because loops 1–3 were trained directly. If so, that's a strong argument for RLTT before RQ3.
3. Compare with the RQ1 curves from `ouro_sft` (before RL).

---

## 6. Choosing the best checkpoint (for RQ3/RQ4)

```
best = argmax over {Ouro GRPO, Ouro RLTT} of val success at depth 4
tie (within CI) → prefer the one with higher val success at depths 1–2
                  (more room for the RQ3 controller to save compute)
```

Then **Stage 4:** re-run RQ1 Evaluation B (per-turn, same states) on `best` with Umit's harness → `oracle_labels_v2.jsonl`.

If neither method beats `ouro_sft` (Gate G4 fails): report the instability analysis as the RQ2 finding and use `ouro_sft` + labels v1 for RQ3 (fallback (a)).

---

## 7. What to log and report

The same metrics as RQ2.1 (learning curves, sample efficiency, reward variance, entropy, gradient norm, KL, zero-variance groups, echo-trap), **plus:**

| Extra metric | Why |
|---|---|
| Per-loop action accuracy during training (loop 1..4 readouts on val) | Do intermediate loops improve under RLTT but not under GRPO? |
| Per-loop gradient norm (RLTT) | Is the credit actually spread across loops? |
| Loop agreement: % of turns where loop k's argmax = loop 4's | Does the action "settle" earlier after training? |
| Loop-collapse check: ‖h^(k+1) − h^(k)‖ over training | Do later loops become near-identity (wasted compute)? |

---

## 8. Final comparison tables (with RQ2.1)

**Table A: main result (test, matched rollout budget)**

| Model / method | Sokoban success | NESTful win rate | FLOPs/episode | Episodes to 90% of final |
|---|---|---|---|---|
| Qwen SFT | | | | — |
| Qwen GRPO | | | | |
| Ouro SFT (d=4) | | | | — |
| Ouro GRPO (d=4) | | | | |
| Ouro RLTT (d=4) | | | | |

**Table B: stability:** reward variance, entropy trend, grad-norm spikes, echo-trap rate for each RL run.

**Table C: depth curves after RL:** success at d=1..4 for Ouro SFT / GRPO / RLTT.

---

**Matching with Qwen:** Qwen trains on an RTX 3090 and Ouro on the A100, so comparisons are matched on **rollout count**. GPU-hours are reported separately (`rq22_compute_used`).

---

## 9. Folder contents

| Path | Contents |
|---|---|
| `configs/` | `grpo_{env}.yaml`, `rltt_{env}.yaml`, `rltt_linear_w_sokoban.yaml` (all import `configs/common/grpo_config.yaml` unchanged) |
| `scripts/` | `run_rl.py` (`--loss grpo|rltt`), `eval_depths.py` (post-RL sweep), `select_best.py`, `resweep_labels.py` (Stage 4, calls the RQ1 scripts on `best_ouro`) |
| `analysis/` | `make_figures.py`, `make_tables.py` |
| `results/` | `train_curves.csv`, `per_loop_curves.csv`, `depth_after_rl.csv`, `best_ouro.json`, `oracle_labels_v2.jsonl` (hand-off) |
| `outputs/rq2_2_ouro_grpo_rltt/` | raw rollouts (gitignored) |

## 10. Report checklist (`rq2_2_ouro_grpo_rltt_report.pdf`)

| Item | File stem |
|---|---|
| Learning curves: Ouro GRPO vs RLTT vs Qwen GRPO (vs episodes) | `rq22_learning_curves` |
| Stability per run | `rq22_stability` |
| Per-loop readout accuracy during training | `rq22_per_loop_accuracy` |
| Success vs inference depth: SFT / GRPO / RLTT | `rq22_depth_curves_before_after` |
| Loop-k agreement with loop 4 | `rq22_loop_agreement` |
| Tables A, B, C + compute used | `rq22_main_comparison`, `rq22_stability`, `rq22_depth_after_rl`, `rq22_compute_used` |

The report also includes: the RLTT loss derivation and weights, the best-checkpoint decision, the dated run log, and deviations.

## 11. Deliverables

- [ ] RLTT loss plug-in + per-loop log-probs in `OuroEngine`
- [ ] Checkpoints: `ouro_sft` (Stage 1), `ouro_grpo_{sokoban,nestful}`, `ouro_rltt_{sokoban,nestful}`, registered
- [ ] Post-training depth sweeps (d=1..4 + gate)
- [ ] `best_ouro` choice + reasoning; `oracle_labels_v2.jsonl` (Stage 4), marked `ready`
- [ ] Compiled `rq2_2_ouro_grpo_rltt_report.pdf`
