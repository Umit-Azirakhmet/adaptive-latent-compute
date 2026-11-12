# RQ1 — Where Does Extra Depth Help? (Fixed-Depth Sweep)

**Owner:** Umit
**Folder:** `experiments/rq1_depth_sweep/` · **Report:** `report/` → `rq1_depth_sweep_report.pdf`
**GPU:** RTX 3090 #2 (inference only)
**Training:** none (evaluation only)
**Depends on:** `01_common_setup.md` §1–9; SFT checkpoints (Stage 1)
**Feeds:** RQ3 (oracle labels v1, gate baseline curves), the final report's "where" result

---

## 1. Question and hypothesis

**RQ1:** Where along multi-turn agent trajectories does extra recurrent depth improve performance?

**H1:** The gains from more depth are concentrated on a **minority of turns** (planning, dependency, recovery), while routine turns are already correct at depth 1.

**Refuted if:** the accuracy gain from d=1 to d=4 is roughly the same across all turn types.

---

## 2. Conditions

| Condition | Model | Depth setting | Purpose |
|---|---|---|---|
| Ouro d=1 | `ouro_sft` | `total_ut_steps=1`, gate off | Minimum thinking |
| Ouro d=2 | `ouro_sft` | `total_ut_steps=2`, gate off | |
| Ouro d=3 | `ouro_sft` | `total_ut_steps=3`, gate off | |
| Ouro d=4 | `ouro_sft` | `total_ut_steps=4`, gate off | Full thinking (trained depth) |
| Ouro gate τ | `ouro_sft` | `total_ut_steps=4`, `early_exit_threshold ∈ {0.3,0.5,0.7,0.9}` | Ouro's built-in controller; reused as the RQ3 baseline |
| **Qwen** | `qwen_sft` | n/a | Dense reference |
| *(optional)* base few-shot | `Ouro-1.4B`, `Qwen3-1.7B-Base` without SFT | as above | Shows what SFT changed |

Use the **same prompts, test instances and decoding** in every condition. Decoding is **greedy** (deterministic), so differences come only from depth.

**Notes from the Task A pilot (n = 3–10, sanity checks only):**
- Base Ouro collapsed at d=1 (0% valid actions on Sokoban, empty outputs on NESTful) and drifted into prose at d ≥ 3. Task A recommended "don't use d=1" for the **base** model. For RQ1, **d=1 stays in the sweep**, because how depth matters is the question. It runs on the SFT checkpoints, which should fix the format.
- Depth effects looked non-monotonic (Sokoban 0.50 / 0.00 / 0.33 at d=2/3/4). At n=6 that's noise, but test it at scale (§5 non-monotonic analysis).
- **Constrained decoding:** off for the main results; on as a secondary view (§3), reported separately.

---

## 3. Evaluation A: full episodes ("% solved")

The agent plays each test task from start to finish. Its own actions change the state.

| Env | Instances |
|---|---|
| Sokoban | 300 test puzzles per difficulty (easy/medium/hard) |
| NESTful | Full test split, bucketed by 2 / 3 / 4+ calls |

**Record per episode:** solved, turns used, invalid turns, **valid-format rate**, depth used per turn (for the gate: realized average loops per token), tokens, C_compute, FLOPs, latency, GPU.

**Main output:** a table and plot of **success vs depth** per environment and difficulty, with Qwen as a horizontal reference line. Also a plot of **valid-format rate vs depth**, so format failures are kept separate from skill failures.

**Secondary view:** repeat Evaluation A at d=1..4 with constrained decoding on. The gap between constrained and unconstrained at each depth shows how much of the depth effect is about formatting.

**Official NESTful:** also run the single-shot official evaluation (`nestful_official`) once per depth and for Qwen, reported in its own table.

---

## 4. Evaluation B: per-turn, same states ("% correct by turn type")

This is the core of RQ1. Every depth sees **exactly the same state**, so comparisons are fair turn by turn.

**Procedure:**
1. For each test instance, take the **reference path** (solver path for Sokoban, gold call sequence for NESTful).
2. Add **perturbed states** to create recovery turns (`01_common_setup.md` §5). Aim for ≥ 300 recovery states per environment.
3. At every state, ask the model for **one action** at each depth (d=1..4) and once for Qwen.
4. Judge each action with the **per-turn checker** (§6 of common setup).
5. Attach the turn-type label (Planning / Dependency / Routine / Recovery).

**Output table (per env):**

| Turn type | # turns | Ouro d=1 | d=2 | d=3 | d=4 | Qwen |
|---|---|---|---|---|---|---|
| Planning | | | | | | |
| Dependency | | | | | | |
| Routine | | | | | | |
| Recovery | | | | | | |

**Also plot:**
- Per-turn accuracy vs depth, one line per turn type
- Gain (d=4 − d=1) by turn type, by difficulty, and by position in the episode (early / middle / late)
- Fraction of all turns that need depth > 1 (from the oracle labels below)

---

## 5. Oracle depth labels (output for RQ3)

For every state in Evaluation B:

```
oracle_depth(state) = smallest d ∈ {1,2,3,4} whose action is correct
                    = "none" if no depth is correct
```

**Also record:**
- **Non-monotonic cases:** correct at a lower depth but wrong at a higher one (e.g. right at d=2, wrong at d=3). Report how often this happens; it shows how noisy depth effects are.
- The full 4-depth correctness vector per state, not just the minimum, so RQ3 can use other label definitions later.

**Saved file:** `oracle_labels_v1.jsonl` with `{env, instance_id, turn_idx, turn_type, difficulty, state_hash, correct_at_depth: [b1,b2,b3,b4], oracle_depth}`.

> Labels are **model-specific**. These come from `ouro_sft`. RQ3 normally uses labels v2 from the best RQ2 checkpoint (Stage 4, run by Akash with this same harness). v1 is the fallback.

---

## 6. Additional analyses (if time)

1. **Gate behaviour:** at each threshold, which turn types does Ouro's gate give more loops to? Does that match where depth actually helps (Evaluation B)? This motivates RQ3: *does confidence-based stopping spend depth in the right places?*
2. **Logit-lens per loop:** for a sample of turns, decode the action from the loop-1, 2, 3 and 4 hidden states. At which loop does the answer settle, and does that depend on turn type?
3. **Difficulty scaling:** does the d=1 → d=4 gain grow with grid size or chain length?

---

## 7. GPU and effort estimate

- Runs on **RTX 3090 #2**. Fixed-depth runs can use **vLLM** (`hf_overrides={"total_ut_steps": d}`) for speed; gate runs must use HF transformers (the existing `OuroEngine`).
- Rough volume: (4 depths + 4 gate settings + Qwen) × (~900 Sokoban + NESTful test episodes) for Evaluation A, plus all states × 5 models for Evaluation B. Expect about a day of GPU time; run it at night.
- **Latency** is compared only within this GPU. The final cross-model latency table is re-measured on the A100 (master plan §5).
- **Stage 4 re-use:** Akash re-runs Evaluation B on `best_ouro` with these same scripts, so keep them parameterized by checkpoint path.

---

## 8. Folder contents

| Path | Contents |
|---|---|
| `configs/` | `eval_a_{env}_d{1..4}.yaml`, `eval_a_{env}_gate{τ}.yaml`, `eval_a_{env}_qwen.yaml`, `eval_b_*.yaml`, `constrained_*.yaml` |
| `scripts/` | `run_eval_a.py`, `run_eval_b.py`, `build_oracle_labels.py` |
| `analysis/` | `make_figures.py`, `make_tables.py` |
| `results/` | `episode_summary.csv`, `turn_type_summary.csv`, `gate_summary.csv`, `oracle_labels_v1.jsonl` (hand-off) |
| `outputs/rq1_depth_sweep/` | raw `rq1_episodes.jsonl`, `rq1_turns.jsonl` (gitignored) |

## 9. Report checklist (`rq1_depth_sweep_report.pdf`)

| Item | File stem |
|---|---|
| Success vs depth, Qwen dashed reference | `rq1_success_vs_depth` |
| Per-turn accuracy by turn type vs depth | `rq1_turn_accuracy_by_type` |
| Gain d=1→4 by turn type / difficulty / position | `rq1_gain_by_turn_type` |
| Valid-format rate vs depth (± constrained) | `rq1_format_validity_vs_depth` |
| Gate success vs compute, with fixed depths | `rq1_gate_success_vs_compute` |
| Oracle-depth histogram by turn type | `rq1_oracle_depth_hist` |
| Tables: eval sets, Evaluation A, Evaluation B, non-monotonic rates | `rq1_eval_sets`, `rq1_episode_results`, `rq1_turn_type_accuracy`, `rq1_nonmonotonic` |

The report also includes: the evaluation protocol table, prompt examples (appendix), the dated run log, and deviations from this plan.

## 10. Deliverables

- [ ] Raw logs + summaries (above)
- [ ] `oracle_labels_v1.jsonl` and `gate_summary.csv`, marked `ready` in `artifacts/registry.yaml`
- [ ] Compiled `rq1_depth_sweep_report.pdf` with all figures/tables above
- [ ] Gate G3 decision (does depth matter enough to justify RQ3?), sent to Akash
