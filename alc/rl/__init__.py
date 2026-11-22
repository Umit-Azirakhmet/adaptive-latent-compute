"""Shared RL trainer (Stage 0c; RQ2.1 owner Vlad, RQ2.2 plugs in RLTT).

* :mod:`alc.rl.config`      — GRPOConfig + YAML loading (``base:`` inheritance)
* :mod:`alc.rl.trainer`     — GRPOTrainer (rollout → rewards → group advantages → loss → update)
* :mod:`alc.rl.losses`      — pluggable losses (``grpo``; ``rltt`` in RQ2.2)
* :mod:`alc.rl.rewards`     — Sokoban / NESTful episode rewards (RQ2.1 §3)
* :mod:`alc.rl.curriculum`  — task-instance curricula (RQ2.1 §2)
* :mod:`alc.rl.rollout`, :mod:`alc.rl.generation` — batched multi-episode rollouts
* :mod:`alc.rl.scoring`     — action-token log-probs / entropy, reference via disabled adapter
* :mod:`alc.rl.policy_setup` — merged-SFT + new-LoRA policy, checkpoints
"""
