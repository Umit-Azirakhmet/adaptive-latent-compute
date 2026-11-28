# RQ4 decisions log (spec ↔ code)

Spec = `designs_to_do/RQ4_multiagent_budget.md`. RQ3 decisions (R1-R20) apply unless stated.
Scope (Akash, 2026-11-27): **frugal RQ4, Sokoban only**, about one day: few-shot roles (no role SFT), one learned λ,
few steps, a reduced test set.

## M1. Roles adapted to a backbone SFT'd only to emit moves
- `ouro_sft` was trained on one prompt format: board → one move in `<answer>…</answer>`. Free-text roles (planner
  sub-goal sentences, validator "REJECT: reason") would mostly fail on format, not on depth.
- **Executor:** exactly the single-agent prompt (so it is the RQ1-RQ3 model behaviour), plus a line with the planner's
  suggested moves and any validator rejection in its last user message.
- **Planner:** proposes its next up-to-3 moves as `<answer>A || B || C</answer>` (the `||` form is in the SFT
  instruction). Spec: a sub-goal sentence. The move plan is checkable with the solver (optimal-prefix length).
- **Validator:** forced choice between `APPROVE` and `REJECT`, read out from the log-probabilities of the two
  continuations at the chosen depth (always parseable; no reason string). Its cost: 2 scoring passes (FLOPs) and the
  chosen verdict's tokens (C_compute and budget).
- Planner and validator see the current board only (spec: shared history), to keep their prompts short; the executor
  sees the full history, as in single-agent play.
- Planner runs at the first step, every 3 executed moves, after a step with a rejection, and when the executor
  leaves the plan. Max 2 retries after rejections, then the last proposal is executed (spec §2). Unparseable executor
  output is executed without validation (the env scores it invalid).

## M2. Budget
- Cost of a role turn = d · n (n = generated tokens; validator: tokens of the chosen verdict). B = median team cost of
  the all-d=2 team (P2/E2/V2) on val boards (spec §4). Soft cap: after b ≤ 0 every role runs at d = 1; these turns
  are marked `forced` and excluded from the REINFORCE loss (`turn_inputs`).
- The same B applies to every condition, including the fixed ones and the single agent (spec §5 "same budget B").

## M3. Single agent and no-validator conditions run through the same team code
- `TeamConfig.single_agent()`: no planner, no validator, role id 0; tested to reproduce the RQ3 single-agent rollout
  move for move.

## M4. Feasibility probe: few-shot roles do not work on this backbone (2026-11-27, val states, no training)
`scripts/probe_roles.py`, 300 val tune reference states (100 per difficulty); `results/probe_{validator,planner}.csv`.
- **Validator at chance at every depth:** balanced accuracy 0.478 / 0.500 / 0.515 / 0.550 at d = 1..4. d = 1-2 approve
  almost everything (good-move approval 0.907 / 1.000, bad-move rejection 0.050 / 0.000); d = 3-4 reject about
  two-thirds of all moves (good-move approval 0.340 / 0.433, bad-move rejection 0.690 / 0.667; deadlocks 0.528 / 0.583).
  APPROVE-REJECT log-probability margins are small (|Δ| ≤ 1.7 nats).
- **Planner:** parse rate 0.000 / 0.170 / 1.000 / 1.000; mean plan length 0 / 0.18 / 1.19 / 1.75 (mostly one move);
  first move optimal 0.000 / 0.047 / 0.397 / 0.660, against the executor's own single-move accuracy on the same states
  0.200 / 0.380 / 0.710 / 0.763. At d ≤ 2 the planner writes free text ("Moves: 1. 2. 3.") or repeated moves.
- **Implication:** by the decision rule set before the probe, learned allocation cannot rescue a validator that is at
  chance; role SFT (`ouro_team`) would be needed for a team to help. The fixed conditions are still run to document
  team vs single agent at matched compute (spec §8: "a valid negative finding, with validator precision as the
  diagnosis").

## M5. Role-backbone ablation (Akash, 2026-11-27)
- Question: is the team's failure caused by the SFT backbone's narrowing (trained only for board → move), and how do the
  base, SFT and RL backbones behave as executor when the planner/validator are the base model?
- **Probe** of the base model (`ouro_base`) and the RL model (`rl/rq22_ouro_grpo_sokoban_curriculum_s0`, GRPO, the best
  RQ2 Ouro checkpoint on val) with the same 300 val states as the SFT probe (M4).
- **Teams** on the 300 test boards with the planner and validator = base model and the executor = base / SFT / RL; all
  roles at d = 3; plus the all-SFT team at the same depths, and single agents at d = 3 for each backbone.
- **No budget cap** in the ablation (`--budget none`): it measures what each backbone combination can do; compute is
  reported. Results are kept apart from the capped conditions (`--tag ablation`: own episode folder and CSV).
- Each backbone is a separate engine in one process (`eval_team.engine_for`); `TeamRunner(engines={role: engine})`.
- Known from the common setup (G1, 500 easy val boards): the base model alone solves 0 / 6.0 / 4.8 / 6.2% at d = 1..4,
  with per-turn accuracy ≈ 3%, so a base executor is expected to fail; it is run for completeness of the grid.
