# Handoff: RQ3 (depth controller) and RQ4 (multi-agent budget)

Written 2026-11-25, on branch `rq2_2-ouro-grpo-rltt`, for whoever picks up RQ3 and RQ4.
Specs: [RQ3](designs_to_do/RQ3_depth_controller.md), [RQ4](designs_to_do/RQ4_multiagent_budget.md), [master plan](designs_to_do/00_master_plan.md), [common setup](designs_to_do/01_common_setup.md).
Full RQ2 write-up: [rq2_sokoban_report.pdf](experiments/rq2_2_ouro_grpo_rltt/report/rq2_sokoban/rq2_sokoban_report.pdf). Choices that differ from the specs: [DECISIONS.md](experiments/rq2_2_ouro_grpo_rltt/report/DECISIONS.md) (D1–D12).

**Labels:** "computed" = I computed it from files in this repo on 2026-11-25. Nothing was run on a GPU for this handoff.

---

## 1. Read this first

1. **The RQ1 ground truth exists**, `experiments/rq1_depth_sweep/results/oracle_labels_v1.jsonl` (10,225 states, `ouro_sft`). Three limits:
   - **It is on the test split.** Use it for evaluation. Training the supervised MLP on it and then testing on the same states would be leakage.
   - **It has no prompts, only state hashes.** The prompts are in `outputs/rq1_depth_sweep/eval_b_states.jsonl`, which is gitignored. I did not find it on this machine (Umit may have it).
   - **It matches `ouro_sft` only.** The spec says labels must come from the same backbone the controller uses.
2. **`best_ouro` is not chosen and `oracle_labels_v2` does not exist.** Section 4 has the two options and my recommendation.
3. **RL (RQ2.1/RQ2.2) ran on Sokoban only.** There is no NESTful RL checkpoint.
4. **The bar for RQ3 is high.** On Sokoban, fixed d=3 has about the same test success as d=4 (25% less `C_compute`), and the exit gate at 0.3 has about the same with 35% less (Section 3.3).
5. **`alc/controller/` and `alc/multiagent/` do not exist yet.** The `DepthController` and `PlannerExecutorLoop` interfaces are stubs.

---

## 2. What is ready

| Item | Where | State |
|---|---|---|
| `ouro_sft`, `qwen_sft` | `/backup/users/achowd10/models/adapters/{ouro_sft,qwen_sft}` | ready. **Read-only, don't modify** |
| Ouro GRPO (Sokoban, 50 steps) | `/backup/users/achowd10/models/adapters/rl/rq22_ouro_grpo_sokoban_curriculum_s0` | trained |
| Ouro RLTT (Sokoban, 50 steps) | `.../rl/rq22_ouro_rltt_sokoban_curriculum_s0` | trained |
| Qwen GRPO (Sokoban, 50 steps) | `.../rl/rq21_qwen_grpo_sokoban_curriculum_s0` | trained |
| Intermediate checkpoints | `.../rl/<run_id>_steps` | every 10 steps |
| RQ1 oracle labels v1 | `experiments/rq1_depth_sweep/results/oracle_labels_v1.jsonl` | ready, test split |
| RQ1 gate and depth curves (test, `ouro_sft`) | `experiments/rq1_depth_sweep/results/{gate_summary,episode_summary,turn_type_summary}.csv` | ready |
| Frozen splits | `configs/common/eval_splits.yaml` | ready, never edit |
| `best_ouro`, `oracle_labels_v2`, `controller_rq3.pt`, `ouro_team` | n/a | **do not exist**; the first three are `planned` in `artifacts/registry.yaml`, `ouro_team` is not in it |
| RL checkpoints in the registry | `artifacts/registry.yaml` | **the Ouro ones are not registered**; the two Qwen GRPO entries are still `planned`, with old paths |

Load any checkpoint with `load_policy`; a stacked RL adapter merges its SFT parent itself:
```python
from alc.models import load_policy
pol = load_policy("rl/rq22_ouro_grpo_sokoban_curriculum_s0", depth=4)   # or "ouro_sft"
```

---

## 3. RQ1 ground truth, checked

### 3.1 What a label is
One JSON row per test state: `env, instance_id, turn_idx, turn_type, difficulty, state_hash, correct_at_depth [d1..d4], oracle_depth`.
`oracle_depth` is the smallest depth whose greedy action is correct (strict checker), else `"none"`. The states are on the reference path, plus perturbed states for recovery turns.
Built by [build_oracle_labels.py](experiments/rq1_depth_sweep/scripts/build_oracle_labels.py) from [run_eval_b.py](experiments/rq1_depth_sweep/scripts/run_eval_b.py).

### 3.2 What is in it (computed)

| | Sokoban | NESTful |
|---|---:|---:|
| States | 7,805 | 2,420 |
| Test instances | 897 | 371 |
| Correct at d=1 / 2 / 3 / 4 (%) | 23.9 / 32.1 / 62.7 / 68.6 | 2.8 / 33.2 / 47.9 / 51.6 |
| Some depth is correct (%) | 81.9 | 59.0 |
| `oracle_depth` = 1 / 2 / 3 / 4 / none | 1866 / 1449 / 2374 / 700 / 1416 | 68 / 757 / 436 / 167 / 992 |
| Mean oracle depth, solvable states | 2.30 | 2.49 |
| Mean oracle depth / 4, with none → 4 | 0.652 | 0.777 |

Checks: every Sokoban id is in the first 300 test seeds of its difficulty, and the 371 NESTful ids are exactly the test split. The file has 10,225 rows and 10,225 distinct hashes. RQ1's README says 10,248 states were built; `turn_type_summary.csv` adds up to the same total. The 23 missing are all Sokoban, probably duplicate prompt hashes merged by the builder (not checked).

| Turn type | Sokoban 1 / 2 / 3 / 4 / none | NESTful 1 / 2 / 3 / 4 / none |
|---|---|---|
| Planning | 201 / 282 / 493 / 241 / 300 | 4 / 112 / 59 / 20 / 176 |
| Dependency | 808 / 552 / 1090 / 289 / 112 | 45 / 251 / 213 / 99 / 402 |
| Routine | 607 / 583 / 714 / 115 / 554 | 18 / 331 / 110 / 19 / 191 |
| Recovery | 250 / 32 / 77 / 55 / 450 | 1 / 63 / 54 / 29 / 223 |

**RQ1 verdict** (its report): G3 passes (depth matters). H1 is weak/refuted: the d=1→4 gain is not larger on hard turn types (about 0.40) than on routine (about 0.49). Do not assume depth only helps hard turns.

### 3.3 Fixed depth and exit gate on the test set (`ouro_sft`, RQ1 Eval A)

| Condition | `C_compute` (Sokoban easy/med/hard) | Sokoban easy / med / hard (%) | NESTful 2 / 3 / 4+ (%) |
|---|---|---|---|
| d=1 | 0.25 | 0 / 0 / 0 | 0 / 0 / 0 |
| d=2 | 0.50 | 12.0 / 0.0 / 1.0 | 34.7 / 23.5 / 1.8 |
| d=3 | 0.75 | 62.0 / 19.7 / 9.3 | 67.8 / 38.3 / 15.4 |
| d=4 | 1.00 | 66.3 / 19.0 / 8.7 | 76.9 / 54.3 / 23.7 |
| Gate 0.3 | 0.65 / 0.63 / 0.63 | 66.3 / 18.7 / 8.7 | 73.6 / 53.1 / 22.5 |
| Gate 0.5 | 0.76 / 0.75 / 0.76 | 66.3 / 19.0 / 8.7 | 76.0 / 54.3 / 23.7 |

- **Sokoban: d=3 is within a few points of d=4**, so headroom is small. NESTful loses more from d=4 to d=3 (9 to 16 points).
- **The gate looks cheap but saves no FLOPs in this code.** The HF engine runs all four loops; only `C_compute` (realized loops) drops. FLOPs are identical or nearly so across thresholds in `gate_summary.csv`. Plot both, as the RQ3 spec says. NESTful `C_compute` at gate 0.3 is 0.58.
- **FLOPs are not monotone in depth per episode** (Sokoban easy: 31.2 T at d=2, 28.1 T at d=3, 33.9 T at d=4), because failing episodes run longer.

### 3.4 Pitfalls in the labels
1. **Test split** (above). Rebuild on val or train for supervised training (Section 5.2).
2. **Non-monotonic:** 17.9% of states are correct at some depth and wrong at a larger one, so "smallest correct depth" is not a threshold.
3. **`none` is 23.5%** (18.1% Sokoban, 41.0% NESTful). The spec maps it to 4, which teaches the MLP to spend the most on hopeless states. Report a run that drops `none` too.
4. **Depth-1 labels are optimistic.** Eval A solves 0% at d=1, yet Sokoban d=1 is correct on 23.9% of states. The relabel script records that Eval B scores d=1 more leniently. Of 1,866 Sokoban "1" labels, 513 (27%) are wrong at d=4. Some are likely lucky guesses (four moves).
5. **One greedy answer per state and depth**, so labels are noisy near ties.
6. **RQ1 is one-by-one (sequential) generation; RQ2 validation is batched.** Near-tie actions differ (D9), so don't mix the two in one table.

---

## 4. Decision 1: which backbone and labels?

| | Option A: `ouro_sft` + labels v1 | Option B: RL Ouro + labels v2 |
|---|---|---|
| Labels | exist (test only); for evaluation | must be built; needs `eval_b_states.jsonl` |
| RQ1 depth/gate curves | reusable | must be rerun |
| NESTful | works | no RL checkpoint |
| RL gain used | none | Sokoban only: +3.3 points GRPO (p=0.087), +2.7 RLTT (p=0.243), not clear |

**My recommendation: A first.** It is the spec's fallback, works on both environments, reuses RQ1's curves and needs no relabel. Add B on Sokoban later if the depth check changes the picture. RQ4 also needs one backbone for both environments, and only `ouro_sft` covers both.

**By the spec's rule, G4 passes** (125 and 123 of 300 vs. 115) and `select_best.py` would choose, so A is a deviation to write down. If you take B, GRPO vs. RLTT is a **tie** (6/8 boards, p=0.791). The rule then needs depth-1/2 validation success, which was not run; without it the script keeps GRPO (higher at d=4).

**Before taking B, in order** (the first and last use the GPU; nothing here has been run):
```bash
# 1. depth 1-2 validation, tie-break; repeat for RLTT with --label rltt_sokoban and its own --policy; drop --dry-run to run
python experiments/rq2_2_ouro_grpo_rltt/scripts/eval_depths.py --policy rl/rq22_ouro_grpo_sokoban_curriculum_s0 --label grpo_sokoban --env sokoban --split val --depths 1 2 --skip-gate --skip-b --dry-run
# 2. choose
python experiments/rq2_2_ouro_grpo_rltt/scripts/select_best.py --env sokoban
# 3. labels v2 (exits with code 3 without the v1 states file)
python experiments/rq2_2_ouro_grpo_rltt/scripts/resweep_labels.py --env sokoban --dry-run
```

---

## 5. RQ3: steps

### 5.1 Order of work
1. **Get `eval_b_states.jsonl`**, from Umit (preferred) or by rebuilding: `python experiments/rq1_depth_sweep/scripts/run_eval_b.py --build-states --out <new dir>`. Then check that its state hashes are exactly the v1 ones. If they differ, stop and ask; the label file would not match.
2. **Write `alc/controller/`** (features, MLP, policy, REINFORCE update, harness for all depth policies). Reuse: `OuroEngine.first_loop_state(context)` (mean-pooled loop-1 state over the observation, 2048-d), `set_depth`, per-call `depth` in `generate`, `alc/rl/advantages.group_advantages`, `alc/rl/rewards`, `alc/rl/curriculum`, `alc/ouro/flops.c_compute`.
3. **Cache loop-1 features** for repeated evaluation (the backbone is frozen).
4. **Supervised MLP and uncertainty baseline** (train on non-test labels, 5.2), tune on val.
5. **RL controller**, λ ∈ {0, 0.05, 0.1, 0.2, 0.4} (fallback {0, 0.1, 0.3}), η from 0.01 to 0, G=8, B=16. Pilot on Sokoban first.
6. **Evaluate all policies in one harness on test**, then figures and report. Mark `controller_rq3.pt` ready in the registry.

### 5.2 Labels for the supervised baseline
v1 is test only. `run_eval_b.py` has `--split val` (first 300 seeds per Sokoban difficulty). `--split train` fails for Sokoban: `sokoban_seeds("train")` raises, so a train builder must use `iter_train_seeds`. The SFT model has seen train trajectories, so train-state labels may look shallower than real ones; fresh train seeds are safer.
Suggestion: train on val-split labels, hold out part for early stopping, and keep v1 for the test-time Spearman ρ and over-/under-thinking rates. Val also serves for tuning, so say which use got which boards. Use a separate `--out` and `--results-dir`, or you overwrite RQ1's files; `build_oracle_labels.py` also rewrites RQ1's summary files and the registry, so write your own builder (`resweep_labels.py` shows how).

### 5.3 Watch out for
- **Turn one depth into a batch:** `collect_episodes` takes a single depth for a whole batch. Mixed depths need grouping by depth.
- **The ceiling to aim for** (computed, per state): choosing the best depth is correct on 81.9% of Sokoban states vs. 68.6% at d=4, and 59.0% vs. 51.6% on NESTful. This is optimistic, because it selects on the same noisy answers.
- **Per-turn gains may not become episode wins.** In RQ2.2, about 47% of Ouro episodes ended in an unsolvable position, with the fatal push around move 4. Expect extra depth to matter early; log depth by turn index.
- **In Sokoban a turn is 4 tokens,** so `C_compute` is close to mean depth / 4; FLOPs is dominated by the prompt and the loop-1 pass. Report both.
- **Zero-variance groups are dropped** (14–20% of groups in RQ2); an all-failed group only teaches shaping. Expect this with λ too.
- **Time** (extrapolated from RQ2.2 rollouts, 2.6 h per 50 steps of 128 episodes at d=4, batched, about 3.1 min per step): 100–150 steps × 5 λ is 26–39 h per environment; 3 λ × 100 steps is about 16 h. Mixed depths and the loop-1 pass change this. Pilot first.

### 5.4 Success criteria (H3)
Beat the fixed-depth and gate curves at matched compute, with 25–30% less compute than d=4 at equal success. **Compare against gate 0.3 and d=3, not only d=4**: both already reach roughly that on Sokoban in `C_compute`.

---

## 6. RQ4: steps

1. **Finish RQ3 first** (RQ4 starts from `controller_rq3.pt` plus a role embedding). G5 (~Dec 4) decides whether RQ4 runs at all.
2. **Write `alc/multiagent/`**: Planner, Executor, Validator prompts, shared budget (`b ← b − d·n`, soft cap at 0), up to 2 retries.
3. **Role SFT** → `ouro_team` (about 500 episodes per environment, 1 epoch, LoRA recipe from the common setup). Keep it frozen after. If time is short: few-shot prompts and report validator accuracy anyway.
4. **Set budget B** = median cost of a team episode with every role at d=2, on val.
5. **Run the five conditions** (equal d=2; fixed P3/E1/V3 and P4/E1/V2; learned; no validator; single agent), λ ∈ {0.05, 0.1, 0.2}.
6. **Report at matched compute**, with the validator's confusion matrix against the checker.

**Where RQ2 helps:** the deadlock result gives the Sokoban validator a concrete job: reject pushes that make the board unsolvable. The exact solver (`alc/checker/sokoban_solver.py`) tells you which ones, so precision and recall are measurable. In RQ1, NESTful loses more than Sokoban from d=4 to d=3, so it is the more natural place to see allocation matter; the RQ4 spec also prefers NESTful if only one fits. Depth 1 solved 0% in Eval A, so a "depth 1 after the budget is gone" rule will probably fail the rest of an episode: check the budget-exhaustion rate early.

---

## 7. RQ2 in numbers (300 validation boards, greedy, one seed)

| | SFT → after RL (%) | Newly solved / failed | Difference (points) | McNemar p |
|---|---|---|---|---|
| Qwen GRPO | 25.7 → 32.3 | 25 / 5 | +6.7 ± 3.5 | <0.001 |
| Ouro GRPO | 38.3 → 41.7 | 19 / 9 | +3.3 ± 3.4 | 0.087 |
| Ouro RLTT | 38.3 → 41.0 | 22 / 14 | +2.7 ± 3.9 | 0.243 |
| RLTT vs. GRPO (Ouro) | 41.7 vs. 41.0 | 6 / 8 | −0.7 ± 2.4 | 0.791 |

Limits: one seed, 50 of 200 steps, config not frozen (G2 pilot not run), validation only, linear-weight RLTT not run, no test evaluation of the RL checkpoints.

---

## 8. Environment and rules

- Python: `/home/achowd10/miniconda3/envs/alc/bin/python`. Pins: transformers 4.57.1, torch 2.6.0, huggingface_hub >=0.34,<1.0, peft 0.17.1. Never `pip install -U`; a new package must pass `pip check` and go into `requirements.lock.txt`.
- `HF_HUB_OFFLINE=1`; never download models. Never edit `third_party/`.
- Don't change update-affecting values in `configs/common/grpo_config.yaml` or `grpo_{sokoban,nestful}.yaml`.
- Every new module gets a pytest test; commit after each item. Spec/code disagreements go into a `DECISIONS.md` in the study's report folder. Never invent numbers; raw logs stay in `outputs/`.
- Report tools: `alc_tex` (tectonic) and `alc_svg` (rsvg-convert, poppler) conda envs. Template to copy: `experiments/rq2_2_ouro_grpo_rltt/analysis/sokoban_report/`.
- Tests: `CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 python -m pytest -q tests` (145 passed, 13 skipped on 2026-11-25).

## 9. Open questions for the team

1. Backbone: A or B (Section 4)?
2. Who has `outputs/rq1_depth_sweep/eval_b_states.jsonl` and `rq1_turns.jsonl`?
3. NESTful RL: run it, or take NESTful from `ouro_sft`?
4. More seeds / 200 steps / linear RLTT: before or after RQ3?
5. The branch is ahead of `origin`; the RQ2 report and this file are not pushed.
