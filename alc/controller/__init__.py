"""RQ3 per-turn depth controller (``designs_to_do/RQ3_depth_controller.md``).

Modules: ``features`` (loop-1 features), ``cache`` (feature cache), ``policy`` (controller MLP),
``baselines`` (fixed / uncertainty / oracle / supervised depth rules), ``compute`` (C_compute, FLOPs
incl. the loop-1 pass), ``gate_hook`` (batch-aware realized exit loops), ``rollout`` (episodes with
per-row depth), ``reinforce`` (GRPO-style REINFORCE on depth choices), ``supervised``, ``harness``.
"""
