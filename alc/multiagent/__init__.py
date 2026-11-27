"""RQ4: planner + executor + validator team on Sokoban with a shared depth budget (designs_to_do/RQ4_multiagent_budget.md).

``roles`` builds the role prompts and parses their outputs; ``team`` runs batched team episodes with per-role-turn depth
(fixed per role, or the RQ3 controller with a role embedding), the shared budget and the validator retry loop.
"""
