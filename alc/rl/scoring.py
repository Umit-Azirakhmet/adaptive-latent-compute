"""Batched action-token log-probs (and entropy) for the RL update.

Only the action positions go through the LM head, so prompts, observations and tool
outputs never get gradients (RQ2.1 §4 masking). Works for any
:class:`alc.engine_base.HFPolicyEngine` via its ``_final_hidden`` / ``_lm_head`` hooks;
``per_loop=True`` (Ouro) returns one row per loop for RLTT.

Sequences are ``(prompt_ids, action_ids)`` pairs, right-padded inside a micro-batch.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, Iterator, List, Optional, Sequence, Tuple

import torch

Seq = Tuple[Sequence[int], Sequence[int]]


@dataclass
class TokenScores:
    logprobs: torch.Tensor                 # [T] final loop, or [d, T] with per_loop
    entropy: Optional[torch.Tensor] = None # [T] final loop, detached


def micro_batches(lengths: Sequence[int], max_tokens: int, max_seqs: int) -> List[List[int]]:
    """Group indices (sorted by length) so each group's padded size ≤ ``max_tokens``.

    A single over-long sequence still forms its own group.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out: List[List[int]] = []
    cur: List[int] = []
    longest = 0
    for i in order:
        L = max(longest, lengths[i])
        if cur and (len(cur) + 1 > max_seqs or L * (len(cur) + 1) > max_tokens):
            out.append(cur)
            cur, L = [], lengths[i]
        cur.append(i)
        longest = L
    if cur:
        out.append(cur)
    return out


def _entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits, -1)
    return -(logp.exp() * logp).sum(-1)


def score_sequences(engine: Any, seqs: Sequence[Seq], *, depth: Optional[int] = None, per_loop: bool = False,
                    need_entropy: bool = False, temperature: float = 1.0, grad: bool = False) -> List[TokenScores]:
    """One forward over ``seqs`` (call per micro-batch). Returns per-sequence scores."""
    if not seqs:
        return []
    if per_loop and not getattr(engine, "supports_depth", False):
        raise NotImplementedError("per_loop log-probs need a looped engine")
    pad = engine.tokenizer.pad_token_id if getattr(engine, "tokenizer", None) is not None else 0
    full = [list(p) + list(a) for p, a in seqs]
    T = max(len(s) for s in full)
    ids = torch.full((len(full), T), int(pad if pad is not None else 0), dtype=torch.long)
    mask = torch.zeros((len(full), T), dtype=torch.long)
    for i, s in enumerate(full):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    ids, mask = ids.to(engine.device), mask.to(engine.device)
    rows, pos, tgt, owner = [], [], [], []
    for i, (p, a) in enumerate(seqs):
        if len(a) == 0:
            raise ValueError("empty action")
        for t in range(len(p), len(p) + len(a)):
            rows.append(i)
            pos.append(t - 1)
            tgt.append(full[i][t])
    rows_t = torch.tensor(rows, device=engine.device)
    pos_t = torch.tensor(pos, device=engine.device)
    tgt_t = torch.tensor(tgt, device=engine.device)
    head = engine._lm_head()
    ctx = contextlib.nullcontext() if grad else torch.no_grad()
    with ctx, engine._depth_scope(depth) as used_depth:
        hiddens = engine._final_hidden(ids, mask, used_depth, per_loop)
        per_h = []
        ent = None
        for k, h in enumerate(hiddens):
            logits = head(h[rows_t, pos_t]).float()
            if temperature != 1.0:
                logits = logits / temperature
            lp = logits.gather(-1, tgt_t[:, None]).squeeze(-1) - torch.logsumexp(logits, -1)
            per_h.append(lp)
            if need_entropy and k == len(hiddens) - 1:
                with torch.no_grad():
                    ent = _entropy_from_logits(logits.detach())
    out: List[TokenScores] = []
    start = 0
    for i, (_, a) in enumerate(seqs):
        n = len(a)
        lp = torch.stack([x[start:start + n] for x in per_h], 0) if per_loop else per_h[-1][start:start + n]
        out.append(TokenScores(lp, ent[start:start + n] if ent is not None else None))
        start += n
    return out


def score_all(engine: Any, seqs: Sequence[Seq], *, max_tokens: int, max_seqs: int, depth: Optional[int] = None,
              per_loop: bool = False, temperature: float = 1.0) -> List[torch.Tensor]:
    """No-grad log-probs for many sequences (old / reference policy), CPU float32 tensors."""
    res: List[Optional[torch.Tensor]] = [None] * len(seqs)
    lengths = [len(p) + len(a) for p, a in seqs]
    for mb in micro_batches(lengths, max_tokens, max_seqs):
        scores = score_sequences(engine, [seqs[i] for i in mb], depth=depth, per_loop=per_loop,
                                 temperature=temperature, grad=False)
        for i, s in zip(mb, scores):
            res[i] = s.logprobs.detach().float().cpu()
    return res  # type: ignore[return-value]


@contextlib.contextmanager
def adapter_disabled(engine: Any) -> Iterator[None]:
    """Reference policy = the policy with the RL LoRA switched off (= merged SFT model)."""
    m = engine.model
    if hasattr(m, "disable_adapter"):
        with m.disable_adapter():
            yield
    else:  # pragma: no cover - no adapter: reference == policy
        yield
