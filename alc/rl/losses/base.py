"""Building blocks shared by RL loss plug-ins (GRPO here; RLTT in ``rltt.py``, RQ2.2).

A loss plug-in implements :class:`alc.interfaces.trainer.LossFn`::

    loss, metrics = loss_fn(policy, batch)     # batch: RolloutBatch (one micro-batch)

Conventions (so the trainer can micro-batch without changing the update):

* ``batch.episodes`` may be *shards* of episodes (a subset of their turns);
  ``batch.advantages[j]`` is shard j's episode advantage.
* ``batch.meta["token_normalizer"]`` = number of action tokens in the whole
  optimizer step, so summing the micro-batch losses gives the token-level mean
  over the step (RQ2.1 §4 "loss normalization").
* metrics are **sums** over this micro-batch plus ``"n_tokens"``; the trainer adds them
  up and divides by the token count.
* ``TurnSample.old_logprobs`` ``None`` means fully on-policy (ratio ≡ 1, the detached
  current log-probs are used); ``TurnSample.ref_logprobs`` ``None`` disables the KL term.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from alc.interfaces.trainer import RolloutBatch, TurnSample


def flatten(batch: RolloutBatch) -> Tuple[List[TurnSample], List[float]]:
    if batch.advantages is None:
        raise ValueError("RolloutBatch.advantages is required")
    turns, advs = [], []
    for ep, a in zip(batch.episodes, batch.advantages):
        for t in ep.turns:
            turns.append(t)
            advs.append(float(a))
    return turns, advs


def prompt_ids(policy: Any, t: TurnSample) -> List[int]:
    return list(t.prompt_ids) if t.prompt_ids is not None else policy.encode_prompt(t.context)


def clipped_pg(logp: torch.Tensor, old: torch.Tensor, adv: float, eps: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token PPO-clip loss −min(r·A, clip(r, 1±ε)·A). Returns (loss, ratio, clipped_mask)."""
    ratio = torch.exp(logp - old)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv
    loss = -torch.minimum(unclipped, clipped)
    was_clipped = (clipped < unclipped).detach()
    return loss, ratio.detach(), was_clipped


def kl_penalty(logp: torch.Tensor, ref: torch.Tensor, estimator: str = "k3") -> torch.Tensor:
    """Per-token estimate of KL(π || π_ref) from samples of π.

    k3 (GRPO paper / Schulman): exp(ref − logp) − (ref − logp) − 1  (≥ 0, unbiased).
    k1: logp − ref.
    """
    d = ref - logp
    if estimator == "k3":
        return torch.exp(d) - d - 1.0
    if estimator == "k1":
        return -d
    raise ValueError(f"unknown KL estimator {estimator!r}")


def normalizer(batch: RolloutBatch, turns: List[TurnSample]) -> float:
    n = batch.meta.get("token_normalizer")
    return float(n) if n else float(sum(len(t.action_ids) for t in turns))


def empty_metrics() -> Dict[str, float]:
    return {"n_tokens": 0.0, "pg_loss_sum": 0.0, "kl_sum": 0.0, "entropy_sum": 0.0, "clip_sum": 0.0,
            "ratio_sum": 0.0, "logp_sum": 0.0, "abs_ratio_dev_max": 0.0}
