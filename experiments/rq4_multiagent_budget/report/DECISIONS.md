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
