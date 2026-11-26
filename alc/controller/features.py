"""Loop-1 controller features (RQ3 spec §3 step 1-2, uncertainty baseline §5).

One forward of **one** recurrent loop over the full prompt gives, per context:

* ``pooled``: mean of the loop-1 post-norm hidden state over the current observation's tokens.
  The span is always the **last user message** (:func:`controller_obs_text`), so features from
  RQ1's saved states (``rebuild_context``) and from live env contexts (Sokoban's ``context()`` sets
  ``obs_text`` to the grid only) are computed the same way (DECISIONS R7). With that span it equals
  :meth:`alc.ouro.inference.OuroEngine.first_loop_state` (unit-tested);
* ``entropy`` / ``maxprob``: of the loop-1 next-token distribution at the last prompt position,
  i.e. the first action token (after the ``<answer>`` prefill for Sokoban);
* ``prompt_tokens``: prompt length, for the loop-1 FLOPs (``alc.controller.compute``).

Batches are **right**-padded: with a causal mask, real positions never see the padding, and
positions keep their unpadded ids, so a row's features don't depend on its batch.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from alc.interfaces.policy import ContextLike

FEATURE_VERSION = "loop1-v1"


@dataclass
class Loop1Features:
    pooled: np.ndarray        # [B, H] float32
    entropy: np.ndarray       # [B] float32, nats
    maxprob: np.ndarray       # [B] float32
    prompt_tokens: np.ndarray  # [B] int64
    obs_tokens: np.ndarray    # [B] int64

    def __len__(self) -> int:
        return int(self.pooled.shape[0])

    @staticmethod
    def concat(parts: Sequence["Loop1Features"]) -> "Loop1Features":
        return Loop1Features(*(np.concatenate([getattr(p, f) for p in parts], 0) for f in
                               ("pooled", "entropy", "maxprob", "prompt_tokens", "obs_tokens")))


def observation_token_indices(tokenizer: Any, text: str, obs: Optional[str]) -> Tuple[List[int], List[int]]:
    """``(input_ids, obs_token_idx)`` with the same span rule as ``first_loop_state``."""
    enc = tokenizer(text, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    if obs:
        start = text.rfind(obs)
        if start < 0:
            raise ValueError("observation text not found in the rendered prompt")
        end = start + len(obs)
        idx = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > start and a < end and b > a]
    else:
        idx = list(range(len(ids)))
    if not idx:
        raise ValueError("observation span maps to no tokens")
    return ids, idx


def controller_obs_text(ctx: Any) -> Optional[str]:
    """The pooled span: content of the last user message (else the context's own observation)."""
    for m in reversed(ctx.messages or []):
        if m.get("role") == "user":
            return m.get("content")
    return ctx.observation()


@contextlib.contextmanager
def loop1_scope(engine: Any) -> Iterator[None]:
    """Run the engine at depth 1 with the gate off; restore depth and threshold afterwards."""
    old_d, old_t = engine.depth, engine.exit_threshold
    engine._apply(1, 1.0)
    try:
        yield
    finally:
        engine._apply(old_d, old_t)


@torch.inference_mode()
def loop1_features(engine: Any, contexts: Sequence[ContextLike], *, batch_size: int = 8,
                   max_batch_tokens: Optional[int] = None) -> Loop1Features:
    """Loop-1 features for each context (output order = input order)."""
    if not contexts:
        h = int(engine._causal().config.hidden_size)
        z = np.zeros((0,), np.float32)
        return Loop1Features(np.zeros((0, h), np.float32), z, z, z.astype(np.int64), z.astype(np.int64))
    tok = engine.tokenizer
    enc = []
    for c in contexts:
        text, ctx = engine.render_prompt(c)
        enc.append(observation_token_indices(tok, text, controller_obs_text(ctx)))
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
    chunks: List[List[int]] = []
    for i in order:
        cur = chunks[-1] if chunks else None
        L = len(enc[i][0])
        if cur is None or len(cur) >= batch_size or (max_batch_tokens and L * (len(cur) + 1) > max_batch_tokens):
            chunks.append([i])
        else:
            cur.append(i)
    H = int(engine._causal().config.hidden_size)
    pooled = np.zeros((len(enc), H), np.float32)
    ent = np.zeros(len(enc), np.float32)
    mp = np.zeros(len(enc), np.float32)
    head = engine._lm_head()
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    with loop1_scope(engine):
        for idx in chunks:
            L = max(len(enc[i][0]) for i in idx)
            ids = torch.full((len(idx), L), int(pad), dtype=torch.long)
            mask = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                p = enc[i][0]
                ids[r, :len(p)] = torch.tensor(p)
                mask[r, :len(p)] = 1
            ids, mask = ids.to(engine.device), mask.to(engine.device)
            h = engine._loop_hidden(ids, mask)[0]  # [b, L, H], loop 1, post-norm
            for r, i in enumerate(idx):
                p, oi = enc[i]
                sel = h[r].index_select(0, torch.tensor(oi, device=h.device))
                pooled[i] = sel.float().mean(0).cpu().numpy()
                logits = head(h[r, len(p) - 1]).float()
                logp = torch.log_softmax(logits, -1)
                ent[i] = float(-(logp.exp() * logp).sum())
                mp[i] = float(logp.max().exp())
    return Loop1Features(pooled, ent, mp, np.array([len(e[0]) for e in enc], np.int64),
                         np.array([len(e[1]) for e in enc], np.int64))
