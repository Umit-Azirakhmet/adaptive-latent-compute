"""Standard GRPO loss (RQ2.1 §4; the default plug-in for RQ2.1 and RQ2.2).

loss = Σ_tokens [ −min(r·A, clip(r, 1±ε)·A) + β·KL_k3(π || π_ref) ] / N_tokens(step)

r = π(a_t) / π_old(a_t) on ACTION tokens only; A = the episode's group-normalised
advantage, identical for every turn and token of the episode. For Ouro the log-probs
come from the final loop (``per_loop=False``).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from alc.interfaces.trainer import RolloutBatch
from alc.rl.losses.base import clipped_pg, empty_metrics, flatten, kl_penalty, normalizer, prompt_ids
from alc.rl.scoring import score_sequences


class GRPOLoss:
    name = "grpo"

    def __init__(self, clip_eps: float = 0.2, kl_beta: float = 0.02, kl_estimator: str = "k3",
                 temperature: float = 1.0, depth: Optional[int] = None) -> None:
        self.clip_eps = clip_eps
        self.kl_beta = kl_beta
        self.kl_estimator = kl_estimator
        self.temperature = temperature
        self.depth = depth

    def __call__(self, policy: Any, batch: RolloutBatch) -> Tuple[torch.Tensor, Dict[str, float]]:
        turns, advs = flatten(batch)
        m = empty_metrics()
        if not turns:
            return torch.zeros((), device=policy.device, requires_grad=True), m
        norm = normalizer(batch, turns)
        scores = score_sequences(policy, [(prompt_ids(policy, t), t.action_ids) for t in turns], depth=self.depth,
                                 need_entropy=True, temperature=self.temperature, grad=True)
        total = None
        for t, a, s in zip(turns, advs, scores):
            logp = s.logprobs
            old = t.old_logprobs.to(logp.device) if t.old_logprobs is not None else logp.detach()
            pg, ratio, clipped = clipped_pg(logp, old, a, self.clip_eps)
            tok = pg
            if self.kl_beta and t.ref_logprobs is not None:
                kl = kl_penalty(logp, t.ref_logprobs.to(logp.device), self.kl_estimator)
                tok = tok + self.kl_beta * kl
                m["kl_sum"] += float(kl.detach().sum())
            part = tok.sum()
            total = part if total is None else total + part
            m["n_tokens"] += float(logp.numel())
            m["pg_loss_sum"] += float(pg.detach().sum())
            m["entropy_sum"] += float(s.entropy.sum()) if s.entropy is not None else 0.0
            m["clip_sum"] += float(clipped.float().sum())
            m["ratio_sum"] += float(ratio.sum())
            m["logp_sum"] += float(logp.detach().sum())
            m["abs_ratio_dev_max"] = max(m["abs_ratio_dev_max"], float((ratio - 1).abs().max()))
        return total / norm, m
