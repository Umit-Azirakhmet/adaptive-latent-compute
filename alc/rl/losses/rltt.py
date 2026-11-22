"""RLTT loss plug-in (RQ2.2 §3.2). OWNER: Akash. Skeleton only: the interface is wired, the math is TODO.

    L_RLTT = Σ_k w_k · L_GRPO(log π_k(action tokens)),   k = 1..depth
    KL term: final loop only (same as GRPO, so regularisation is identical across methods)

Everything needed is already in place:

* ``score_sequences(policy, seqs, depth=4, per_loop=True, grad=True)`` → ``TokenScores.logprobs``
  of shape ``[depth, T]`` (row k = loop k+1 through final norm + LM head; row -1 == GRPO's
  log-probs). Verified on GPU against ``OuroEngine.logprobs(per_loop=True)``; a loss on any
  row reaches the shared LoRA.
* ``clipped_pg``, ``kl_penalty``, ``flatten``, ``normalizer``, ``prompt_ids``, ``empty_metrics``
  in :mod:`alc.rl.losses.base`; :class:`alc.rl.losses.grpo.GRPOLoss` is the reference.
* Old log-probs: with the shared config (1 PPO epoch, 1 minibatch) the update is fully
  on-policy, so ``old = logp.detach()`` per loop (ratio ≡ 1), exactly like GRPO. If you ever
  use several updates per batch, the trainer must also store ``TurnSample.old_logprobs_per_loop``
  (``GRPOTrainer._score_reference_and_old`` currently scores the final loop only).
* Config: ``loss: rltt`` + ``loss_kwargs: {weights: uniform | linear}``; the trainer passes
  ``clip_eps, kl_beta, kl_estimator, temperature, depth`` plus ``loss_kwargs``.
* Metrics are sums + ``n_tokens`` (see base.py); add per-loop ones (e.g. ``pg_loss_loop{k}_sum``)
  and they are logged automatically as ``update/pg_loss_loop{k}``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from alc.interfaces.trainer import RolloutBatch
from alc.rl.losses import register_loss


def loop_weights(kind: str, depth: int) -> List[float]:
    if kind == "uniform":
        return [1.0 / depth] * depth
    if kind == "linear":  # w_k ∝ k
        z = depth * (depth + 1) / 2
        return [k / z for k in range(1, depth + 1)]
    raise ValueError(f"unknown RLTT weights {kind!r}")


class RLTTLoss:
    name = "rltt"

    def __init__(self, clip_eps: float = 0.2, kl_beta: float = 0.02, kl_estimator: str = "k3",
                 temperature: float = 1.0, depth: Optional[int] = 4, weights: str = "uniform") -> None:
        self.clip_eps, self.kl_beta, self.kl_estimator = clip_eps, kl_beta, kl_estimator
        self.temperature, self.depth = temperature, depth or 4
        self.weights = loop_weights(weights, self.depth)

    def __call__(self, policy: Any, batch: RolloutBatch) -> Tuple[torch.Tensor, Dict[str, float]]:
        raise NotImplementedError("RLTT loss: TODO (Akash), see the module docstring")


register_loss("rltt", RLTTLoss)
