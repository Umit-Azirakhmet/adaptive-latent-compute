"""Loop-1 reuse: the controller's feature pass *is* loop 1 of the chosen depth (RQ3 spec §3 "Optimization").

Ouro runs its loops in sequence (``OuroModel.forward``): ``h ← norm(layers(h))`` once per loop, and the post-norm
output of loop k is the input of loop k+1. Its KV cache is indexed by ``loop · num_layers + layer``. So, without
touching the model files, a turn is computed as:

1. **Loop 1** over the prompt minus its last token (``total_ut_steps = 1``, fresh ``UniversalTransformerCache``):
   fills cache slots 0..L−1 and gives the loop-1 states the controller pools (same span rule as
   :mod:`alc.controller.features`).
2. The controller picks d per row.
3. **Loops 2..d** over the same tokens, per depth group: Ouro's own decoder layers and final norm, called with
   ``current_ut = 1..d−1`` and the mask / rotary embeddings / positions the model built in step 1 (captured with a
   pre-hook), writing cache slots L..dL−1.
4. ``model.generate`` at depth d with that cache: HF processes only the last prompt token (cache length T−1), then
   decodes. Prompt FLOPs are therefore exactly ``d · T`` per row: the controller adds nothing.

Rows are left-padded with ``generate``'s own position ids, so the result matches plain batched generation at depth d
(unit-tested on a tiny model). The loop-1 next-token entropy is not available here (the last prompt token is only
processed inside ``generate``); rules that need it use the separate feature pass.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from alc.controller.features import Loop1Features, controller_obs_text, observation_token_indices
from alc.interfaces.policy import ContextLike, GenerationConfig
from alc.rl.generation import (BatchJsonComplete, SampledAction, _cut_kwargs, cut_action, sampling_kwargs,
                               stop_token_ids)


def _index_rows(x: Any, rows: torch.Tensor, B: int) -> Any:
    if isinstance(x, torch.Tensor) and x.dim() > 0 and x.shape[0] == B:
        return x.index_select(0, rows.to(x.device))
    if isinstance(x, tuple):
        return tuple(_index_rows(v, rows, B) for v in x)
    if isinstance(x, dict):
        return {k: _index_rows(v, rows, B) for k, v in x.items()}
    return x


def _sub_cache(cache: Any, rows: torch.Tensor, cls: Any, max_size: int) -> Any:
    new = cls(max_size)
    for k, v in zip(cache.key_cache, cache.value_cache):
        new.key_cache.append(None if k is None else k.index_select(0, rows.to(k.device)))
        new.value_cache.append(None if v is None else v.index_select(0, rows.to(v.device)))
    new._seen_tokens = cache._seen_tokens
    return new


@torch.inference_mode()
def sample_actions_reuse(engine: Any, contexts: Sequence[ContextLike], gen: GenerationConfig,
                         choose: Callable[[Loop1Features, List[int]], np.ndarray], *, batch_size: int = 32,
                         max_batch_tokens: Optional[int] = None) -> Tuple[List[SampledAction], Loop1Features, np.ndarray]:
    """Greedy/sampled actions where each row's depth is ``choose(loop-1 features of a chunk, input indices)``.

    Returns ``(actions, features, depths)`` in input order. ``features.entropy`` / ``maxprob`` are NaN.
    """
    if gen.constrained_decoding:
        raise ValueError("constrained decoding is OFF for RL (01 §4.3)")
    tok = engine.tokenizer
    enc = []
    for c in contexts:
        text, ctx = engine.render_prompt(c)
        enc.append((observation_token_indices(tok, text, controller_obs_text(ctx)), ctx.prefill or ""))
    n = len(enc)
    H = int(engine._causal().config.hidden_size)
    pooled = np.zeros((n, H), np.float32)
    depths = np.zeros(n, np.int64)
    out: List[Optional[SampledAction]] = [None] * n
    order = sorted(range(n), key=lambda i: len(enc[i][0][0]))
    chunks: List[List[int]] = []
    for i in order:
        cur = chunks[-1] if chunks else None
        size = len(enc[i][0][0]) + gen.max_new_tokens
        if cur is None or len(cur) >= batch_size or (max_batch_tokens and size * (len(cur) + 1) > max_batch_tokens):
            chunks.append([i])
        else:
            cur.append(i)
    causal, core = engine._causal(), engine._core()
    import sys

    cache_cls = getattr(sys.modules[type(causal).__module__], "UniversalTransformerCache")
    L = int(causal.config.num_hidden_layers)
    pad = tok.pad_token_id
    stop_ids = stop_token_ids(engine, gen)
    cut_kw = _cut_kwargs(engine, gen)
    old_d, old_t = engine.depth, engine.exit_threshold
    try:
        for idx in chunks:
            T = max(len(enc[i][0][0]) for i in idx)
            B = len(idx)
            ids = torch.full((B, T), pad, dtype=torch.long)
            mask = torch.zeros((B, T), dtype=torch.long)
            for r, i in enumerate(idx):
                p = enc[i][0][0]
                ids[r, T - len(p):] = torch.tensor(p)
                mask[r, T - len(p):] = 1
            ids, mask = ids.to(engine.device), mask.to(engine.device)
            pos = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)  # = generate's position ids
            # ---- 1. loop 1 over tokens 0..T-2
            cache = cache_cls(L * 4)
            captured: Dict[str, Any] = {}

            def grab(module, args, kwargs):
                if not captured:
                    captured.update({k: kwargs.get(k) for k in ("attention_mask", "position_ids", "cache_position",
                                                                 "position_embeddings")})
                return None

            h = core.layers[0].register_forward_pre_hook(grab, with_kwargs=True)
            engine._apply(1, 1.0)
            try:
                with engine._batched_generation_scope():
                    o = core(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1],
                             past_key_values=cache, use_cache=True)
            finally:
                h.remove()
            h1 = o[1][0]  # [B, T-1, H] post-norm loop-1 states = input of loop 2
            for r, i in enumerate(idx):
                p, oi = enc[i][0]
                off = T - len(p)
                sel = torch.tensor([off + k for k in oi if off + k < T - 1], device=h1.device)
                pooled[i] = h1[r].index_select(0, sel).float().mean(0).cpu().numpy()
            f = Loop1Features(pooled[idx], np.full(B, np.nan, np.float32), np.full(B, np.nan, np.float32),
                              np.array([len(enc[i][0][0]) for i in idx]), np.array([len(enc[i][0][1]) for i in idx]))
            d_chunk = np.asarray(choose(f, list(idx)), np.int64)
            for r, i in enumerate(idx):
                depths[i] = d_chunk[r]
            # ---- 2-3. loops 2..d per depth group, then generate at depth d
            for d in sorted(set(d_chunk.tolist())):
                rows = torch.tensor([r for r in range(B) if d_chunk[r] == d], dtype=torch.long)
                sub = _sub_cache(cache, rows, cache_cls, L * d)
                hs = h1.index_select(0, rows.to(h1.device))
                kw = _index_rows(dict(captured), rows, B)
                for ut in range(1, d):
                    for layer in core.layers[: L]:
                        hs = layer(hs, attention_mask=kw["attention_mask"], position_ids=kw["position_ids"],
                                   past_key_value=sub, use_cache=True, cache_position=kw["cache_position"],
                                   position_embeddings=kw["position_embeddings"], current_ut=ut)
                    hs = core.norm(hs)
                engine._apply(d, 1.0)
                g_ids, g_mask = ids.index_select(0, rows.to(ids.device)), mask.index_select(0, rows.to(ids.device))
                gk: Dict[str, Any] = {"max_new_tokens": gen.max_new_tokens, "pad_token_id": pad,
                                      "eos_token_id": stop_ids if len(stop_ids) > 1 else stop_ids[0], "use_cache": True,
                                      "past_key_values": sub, **sampling_kwargs(gen)}
                pre = [enc[idx[int(r)]][1] for r in rows]
                if gen.stop_strings:
                    gk["stop_strings"], gk["tokenizer"] = list(gen.stop_strings), tok
                if gen.stop_on_complete_json_object or gen.stop_on_complete_json_array:
                    from transformers import StoppingCriteriaList

                    gk["stopping_criteria"] = StoppingCriteriaList([BatchJsonComplete(
                        tok, T, pre, "{" if gen.stop_on_complete_json_object else "[")])
                if str(engine.device).startswith("cuda"):
                    torch.cuda.synchronize(engine.device)
                t0 = time.perf_counter()
                with engine._batched_generation_scope():
                    g = causal.generate(input_ids=g_ids, attention_mask=g_mask, **gk)
                if str(engine.device).startswith("cuda"):
                    torch.cuda.synchronize(engine.device)
                dt = time.perf_counter() - t0
                new = g[:, T:].tolist()
                for k, r in enumerate(rows.tolist()):
                    i = idx[r]
                    p = enc[i][0][0]
                    a = cut_action(new[k], tok, prefill=enc[i][1], **cut_kw)
                    out[i] = SampledAction(prompt_ids=p, action_ids=a, text=tok.decode(a, skip_special_tokens=True),
                                           prompt_tokens=len(p), generated_tokens=len(a), depth=int(d),
                                           flops=float(engine.estimate_flops(len(p), len(a), int(d))),
                                           latency_s=dt / len(rows), meta={"chunk_size": len(rows), "loop1_reused": True})
    finally:
        engine._apply(old_d, old_t)
    feats = Loop1Features(pooled, np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32),
                          np.array([len(e[0][0]) for e in enc]), np.array([len(e[0][1]) for e in enc]))
    return out, feats, depths  # type: ignore[return-value]
