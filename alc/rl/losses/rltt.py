"""RLTT loss plug-in (RQ2.2 §3.2; Williams et al., ICML 2026, arXiv 2602.10520).

    L_RLTT = Σ_k w_k · L_GRPO(log π_k(action tokens)),   k = 1..depth
    L_GRPO(logp) = Σ_tokens −min(r·A, clip(r, 1±ε)·A) / N_tokens(step),   r = π_k / π_k,old
    + β · KL_k3(π_depth || π_ref)  on the FINAL loop only (identical to GRPO)

* π_k = final norm + LM head applied to the hidden state after loop k
  (``score_sequences(..., per_loop=True)`` → ``[depth, T]``; row -1 is exactly GRPO's log-prob).
* Same episode advantage A_j for every loop, every turn and token of episode j.
* Ratio per loop: ``old = TurnSample.old_logprobs_per_loop[k]`` when the trainer stored it
  (several updates per batch), else the detached current per-loop log-prob (on-policy,
  ratio ≡ 1). With the shared config (1 epoch, 1 minibatch) the update is on-policy, and
  the clipped objective's gradient equals the paper's REINFORCE gradient
  ``−A Σ_k w_k ∇log π_k`` (see report/DECISIONS.md, D2).
* Weights (``loss_kwargs.weights``), all normalised to Σ_k w_k = 1:
  ``exit_pdf`` (default, RQ2.2 main = the paper's main setting: Ouro's frozen exit-gate PDF at each
  token position, detached), ``uniform`` (1/d, ablation), ``linear`` (∝ k, ablation), or an explicit list.
  With ``[0, …, 0, 1]`` RLTT is exactly GRPO (unit-tested).

Metrics (sums + ``n_tokens``; the trainer divides by tokens and logs ``update/<name>``):
``pg_loss`` (weighted total, comparable to GRPO's), ``pg_loss_loop{k}`` / ``logp_loop{k}`` /
``entropy_loop{k}`` / ``clip_loop{k}`` (unweighted, loop k), ``weight_loop{k}``; ``ratio`` /
``clip`` / ``entropy`` / ``logp`` / ``kl`` refer to the final loop like GRPO.

Per-loop gradient norms (spec §7): set ``capture_loop_terms = True`` before a call and the
loss keeps ``loop_terms`` (the d weighted per-loop policy terms, each a scalar on the graph)
and ``kl_term``; the trainer differentiates them separately (``GRPOTrainer._grad_probe``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from alc.interfaces.trainer import RolloutBatch
from alc.rl.losses import register_loss
from alc.rl.losses.base import clipped_pg, empty_metrics, flatten, kl_penalty, normalizer, prompt_ids
from alc.rl.scoring import score_sequences

WEIGHT_KINDS = ("uniform", "linear", "exit_pdf")


def loop_weights(kind: Union[str, Sequence[float]], depth: int) -> Optional[List[float]]:
    """Static loop weights (Σ = 1); ``None`` for the per-token ``exit_pdf`` weights."""
    if not isinstance(kind, str):
        w = [float(x) for x in kind]
        if len(w) != depth or any(x < 0 for x in w) or sum(w) <= 0:
            raise ValueError(f"explicit RLTT weights must be {depth} non-negative numbers, got {kind!r}")
        z = sum(w)
        return [x / z for x in w]
    if kind == "uniform":
        return [1.0 / depth] * depth
    if kind == "linear":  # w_k ∝ k (the paper's "progressive" weights with α = 1)
        z = depth * (depth + 1) / 2
        return [k / z for k in range(1, depth + 1)]
    if kind == "exit_pdf":
        return None
    raise ValueError(f"unknown RLTT weights {kind!r}; use one of {WEIGHT_KINDS} or a list")


class RLTTLoss:
    name = "rltt"
    per_loop = True  # the trainer stores per-loop old log-probs when the update is not on-policy

    def __init__(self, clip_eps: float = 0.2, kl_beta: float = 0.02, kl_estimator: str = "k3",
                 temperature: float = 1.0, depth: Optional[int] = 4,
                 weights: Union[str, Sequence[float]] = "exit_pdf") -> None:
        if depth is None:
            raise ValueError("RLTT needs a looped policy (depth is None: dense model?)")
        self.clip_eps, self.kl_beta, self.kl_estimator = clip_eps, kl_beta, kl_estimator
        self.temperature, self.depth = temperature, int(depth)
        self.weights_kind = weights if isinstance(weights, str) else "explicit"
        self.weights = loop_weights(weights, self.depth)
        self.capture_loop_terms = False
        self.loop_terms: List[torch.Tensor] = []
        self.kl_term: Optional[torch.Tensor] = None

    def __call__(self, policy: Any, batch: RolloutBatch) -> Tuple[torch.Tensor, Dict[str, float]]:
        turns, advs = flatten(batch)
        d = self.depth
        m = empty_metrics()
        for k in range(1, d + 1):
            for key in ("pg_loss", "logp", "entropy", "clip", "weight"):
                m[f"{key}_loop{k}_sum"] = 0.0
        self.loop_terms, self.kl_term = [], None
        if not turns:
            return torch.zeros((), device=policy.device, requires_grad=True), m
        norm = normalizer(batch, turns)
        need_pdf = self.weights is None
        scores = score_sequences(policy, [(prompt_ids(policy, t), t.action_ids) for t in turns], depth=d,
                                 per_loop=True, need_entropy=True, temperature=self.temperature, grad=True,
                                 need_exit_pdf=need_pdf)
        cap = self.capture_loop_terms
        loop_sums: List[Optional[torch.Tensor]] = [None] * d
        kl_total: Optional[torch.Tensor] = None
        total: Optional[torch.Tensor] = None
        for t, a, s in zip(turns, advs, scores):
            lp = s.logprobs  # [d, T]
            if lp.shape[0] != d:
                raise ValueError(f"policy returned {lp.shape[0]} loops, RLTT weights are for {d}")
            old = t.old_logprobs_per_loop.to(lp.device) if t.old_logprobs_per_loop is not None else lp.detach()
            if need_pdf:
                w = s.exit_pdf.to(lp.device)  # [d, T], Σ_k = 1 per token, detached
            else:
                w = torch.tensor(self.weights, device=lp.device, dtype=lp.dtype)[:, None].expand_as(lp)
            tok = None
            for k in range(d):
                pg, ratio, clipped = clipped_pg(lp[k], old[k], a, self.clip_eps)
                wpg = w[k] * pg
                tok = wpg if tok is None else tok + wpg
                if cap:
                    loop_sums[k] = wpg.sum() if loop_sums[k] is None else loop_sums[k] + wpg.sum()
                m[f"pg_loss_loop{k + 1}_sum"] += float(pg.detach().sum())
                m[f"logp_loop{k + 1}_sum"] += float(lp[k].detach().sum())
                m[f"clip_loop{k + 1}_sum"] += float(clipped.float().sum())
                m[f"weight_loop{k + 1}_sum"] += float(w[k].detach().sum())
                if s.entropy_per_loop is not None:
                    m[f"entropy_loop{k + 1}_sum"] += float(s.entropy_per_loop[k].sum())
                if k == d - 1:  # GRPO-compatible final-loop metrics
                    m["clip_sum"] += float(clipped.float().sum())
                    m["ratio_sum"] += float(ratio.sum())
                    m["logp_sum"] += float(lp[k].detach().sum())
                    m["abs_ratio_dev_max"] = max(m["abs_ratio_dev_max"], float((ratio - 1).abs().max()))
            m["pg_loss_sum"] += float(tok.detach().sum())
            if self.kl_beta and t.ref_logprobs is not None:  # final loop only (spec §3.2)
                kl = kl_penalty(lp[-1], t.ref_logprobs.to(lp.device), self.kl_estimator)
                tok = tok + self.kl_beta * kl
                m["kl_sum"] += float(kl.detach().sum())
                if cap:
                    kl_total = self.kl_beta * kl.sum() if kl_total is None else kl_total + self.kl_beta * kl.sum()
            part = tok.sum()  # same accumulation as GRPOLoss -> bit-identical for weights [0,..,0,1]
            total = part if total is None else total + part
            m["entropy_sum"] += float(s.entropy.sum()) if s.entropy is not None else 0.0
            m["n_tokens"] += float(lp.shape[1])
        if cap:
            self.loop_terms = [x / norm for x in loop_sums]  # type: ignore[operator]
            self.kl_term = kl_total / norm if kl_total is not None else None
        total = total / norm  # type: ignore[operator]
        return total, m


register_loss("rltt", RLTTLoss)
