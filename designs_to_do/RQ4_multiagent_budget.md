# RQ4 — Shared Compute Budget in a Planner + Executor + Validator Team

**Owner:** Akash
**Folder:** `experiments/rq4_multiagent_budget/` · **Report:** `report/` → `rq4_multiagent_budget_report.pdf`
**GPU:** A100, or RTX 3090 #2 when free (frozen backbone + tiny controller, so it fits in 24 GB)
**Shared code you own:** `alc/multiagent/`. It extends the existing `alc/interfaces/planner_executor.py` stubs (`Planner`, `Executor`, `PlannerExecutorLoop`) with a `Validator` role and the shared budget.
**Depends on:** RQ3 controller code; the frozen backbone used in RQ3 (`best_ouro`, or `ouro_sft` as fallback)
**Status:** stretch goal (the cheap version, controller-only training)

---

## 1. Question and hypothesis

**RQ4:** Can cooperating agents learn to share a latent-compute budget more effectively than fixed allocation?

**H4:** A learned, role-aware depth allocation achieves higher team success than equal or fixed role-based allocation at matched compute. It gives more depth to the roles and turns where it pays off (expected: planner and validator more than executor).

**Refuted if:** the learned allocation stays near equal, or doesn't beat the fixed splits at matched compute.

---

## 2. Team design

**One Ouro backbone plays all three roles**, switched by role prompts. One depth controller serves all roles, with a **role embedding** as input.

| Role | NESTful | Sokoban |
|---|---|---|
| **Planner** | At the start (and after 2 rejected attempts): writes a short ordered plan of calls, e.g. `1. get_city(user) 2. get_weather(city) 3. to_celsius(temp)` | Every 3 moves (and after a rejection): states a sub-goal, e.g. `push box at (2,3) right onto target (2,5)` |
| **Executor** | Each step: outputs the next single call (JSON), following the plan and earlier outputs | Each step: outputs one move |
| **Validator** | Reviews the executor's **proposed** call before execution → `APPROVE` or `REJECT: <short reason>` | Reviews the proposed move → `APPROVE` or `REJECT` (e.g. it would create a deadlock) |

**Turn protocol (one environment step):**
```
[Planner if needed] → Executor proposes → Validator checks
   APPROVE → action executed in the environment
   REJECT  → Executor retries (max 2 retries), then the action is executed anyway
```
- All roles see the shared history (plan, past actions, results, rejections).
- The final answer (NESTful) also goes through the validator.
- Every role turn uses compute and gets a depth from the controller.

---

## 3. Role SFT (small, before RQ4)

The backbone was trained single-agent, so role prompts are new to it. A small SFT teaches the formats. It's done **once** and then the backbone is frozen again.

| Role | Data source |
|---|---|
| Planner | Gold call sequence (NESTful) / solver sub-goals (Sokoban), written as plans |
| Executor | Gold calls / solver moves given the plan |
| Validator | 50% gold actions → `APPROVE`; 50% perturbed actions (wrong argument / non-optimal or deadlocking move) → `REJECT` |

Use the same LoRA recipe as the common SFT (§7 of common setup), ~500 episodes per environment, 1 epoch. Output: `ouro_team`.

> If time is very short, skip role SFT and rely on few-shot role prompts. Report validator accuracy either way.

---

## 4. Shared budget

- **Budget unit:** depth-weighted tokens, `cost = d · n` per role turn.
- **Episode budget B:** set from data. B = the median cost of a team episode with **every role at depth 2** (measured on val). So the team can't run everything at depth 4.
- **Update:** `b_{t+1} = b_t − d · n` after every role turn (any role).
- **Soft cap:** once `b_t ≤ 0`, every role runs at depth 1. The episode continues; nobody stops.
- The controller sees the normalized remaining budget `b_t / B` at every decision.

---

## 5. Conditions

| # | Condition | How depth is chosen | Purpose |
|---|---|---|---|
| 1 | **Equal** | All roles d = 2 | Simple baseline |
| 2 | **Fixed role-based** | Planner 3, Executor 1, Validator 3 (hand-picked; also try P4/E1/V2) | "Common sense" baseline |
| 3 | **Learned (ours)** | RQ3 controller + role embedding, trained with team reward | Main method |
| 4 | **No validator** | Planner + Executor only, learned allocation | Does the validator earn its share of the budget? |
| 5 | **Single agent** | RQ3 controller, no roles, same budget B | Is splitting into roles worth it at all? |

Report everything at **matched compute**: sweep λ for the learned conditions and plot them against the fixed conditions on one success-vs-compute figure.

---

## 6. Training (cheap version)

- Backbone **frozen** (`ouro_team`); train **only the controller ϕ**.
- Initialize ϕ from the RQ3 controller; the role embedding is new (3 roles × 16 dims).
- Team reward: `R = R_task − λ · C_compute(team)`, where the compute covers all roles. Every role turn in the episode gets the same advantage.
- GRPO-style REINFORCE exactly as in RQ3 §4. G = 8, B = 16, ~100 steps, λ ∈ {0.05, 0.1, 0.2}.
- **Full version (not planned):** AT-GRPO (per-agent, per-turn advantages) training the backbone too. List it as future work.

---

## 7. Evaluation

| Metric | What it shows |
|---|---|
| Team success / win rate at matched compute | H4 main result |
| Mean depth per role | Who gets the compute? |
| Budget share per role (% of B used) | Same, as a fraction |
| Role allocation ratios | Planner ÷ Executor, Validator ÷ Executor |
| Allocation vs difficulty | Does the split shift as tasks get harder? |
| Validator reject rate; precision/recall of rejections (vs the checker) | Is the validator useful or just costly? |
| Retry rate and retry success | Do rejections lead to fixes? |
| Budget-exhaustion rate | How often the team hits the soft cap, and at which turn |
| Depth when budget is low vs high | Does the controller save budget for later turns? |

**Key figures:**
1. Success vs compute: all 5 conditions
2. Stacked bar: budget share per role, per condition and difficulty
3. Mean depth per role over the episode timeline

---

## 8. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Team is worse than single agent at every budget (format errors, coordination failures) | A valid negative finding. Report it, with validator precision as the diagnosis |
| Validator approves everything / rejects everything | Rebalance validator SFT data; report its confusion matrix |
| No time for role SFT | Few-shot role prompts only |
| No time for both environments | NESTful only (the most natural fit for planner/executor/validator) |

---

## 9. Folder contents

| Path | Contents |
|---|---|
| `configs/` | `team_{condition}_{env}.yaml` (equal, fixed_P3E1V3, fixed_P4E1V2, learned_lam{λ}, no_validator, single_agent), `role_sft.yaml` |
| `scripts/` | `build_role_sft_data.py`, `run_role_sft.py`, `train_team_controller.py`, `eval_team.py` |
| `analysis/` | `make_figures.py`, `make_tables.py` |
| `results/` | `conditions_summary.csv`, `role_allocation.csv`, `validator_confusion.csv` |
| `outputs/rq4_multiagent_budget/` | raw team rollouts (gitignored) |

## 10. Report checklist (`rq4_multiagent_budget_report.pdf`)

| Item | File stem |
|---|---|
| Team success vs compute, 5 conditions | `rq4_success_vs_compute` |
| Budget share per role, per condition and difficulty | `rq4_budget_share_by_role` |
| Mean depth per role over the episode timeline | `rq4_depth_timeline` |
| Validator confusion matrix vs checker | `rq4_validator_confusion` |
| Tables: conditions at matched compute; role allocation; compute used | `rq4_conditions`, `rq4_role_allocation`, `rq4_compute_used` |

The report also includes: the role prompts (appendix), a turn-protocol diagram, budget-setting details, the dated run log, and deviations.

## 11. Deliverables

- [ ] `alc/multiagent/` (roles, protocol, shared budget)
- [ ] `ouro_team` (role SFT) checkpoint, registered
- [ ] Learned role-aware controllers for each λ
- [ ] Compiled `rq4_multiagent_budget_report.pdf`
