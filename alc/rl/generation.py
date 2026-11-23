"""Batched action sampling for RL rollouts (many episodes advance one turn together).

``engine.generate`` handles one context per call; with B x G = 128 episodes per step that
is far too slow. :func:`sample_actions` renders each context exactly like
:meth:`alc.engine_base.HFPolicyEngine.render_prompt`, left-pads a chunk, and calls
``model.generate`` once per chunk.

Two things matter for RL correctness:

1. **The sampling distribution is the policy π.** ``top_k=0``, ``top_p=1``, no repetition
   penalty and ``temperature`` are passed explicitly, so the model's own
   ``generation_config.json`` defaults (e.g. top_k=20) can never sneak in.
2. **The action tokens are exactly the sampled ones.** Each row is cut at the first point
   where generation should have stopped for *that* row (end-of-turn/EOS token kept,
   stop string or closed JSON object), so padding emitted after a row finished is never
   scored. Batch-aware stopping criteria end the call once every row is done.

With ``batched=False`` (default for Ouro, whose recurrent KV cache is not validated with
left padding) contexts go one by one through ``engine.generate`` and the same cut rule
is applied, so both paths give the same kind of output.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence

import torch

from alc.interfaces.policy import ContextLike, GenerationConfig, as_context
from alc.nestful.stopping import find_first_top_level


@dataclass
class SampledAction:
    prompt_ids: List[int]
    action_ids: List[int]
    text: str                     # decoded action, prefill excluded (what env.step gets)
    prompt_tokens: int
    generated_tokens: int
    depth: int
    flops: float
    latency_s: float              # this row's share of the generate() wall time
    meta: Dict[str, Any] = field(default_factory=dict)


def stop_token_ids(engine: Any, gen: GenerationConfig) -> List[int]:
    tok = engine.tokenizer
    ids = [tok.eos_token_id]
    if gen.stop_on_turn_end:
        ids += [i for i in getattr(engine, "_turn_end_ids", []) if i not in ids]
    return [int(i) for i in ids if i is not None]


def _first_true(n: int, pred) -> int:
    """Smallest k in 1..n with pred(k) True, assuming pred is monotone; n+1 if none."""
    if n == 0 or not pred(n):
        return n + 1
    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def cut_action(ids: Sequence[int], tokenizer: Any, *, stop_ids: Sequence[int], pad_id: Optional[int],
               stop_strings: Optional[Sequence[str]] = None, json_opener: Optional[str] = None,
               prefill: str = "") -> List[int]:
    """Return the prefix of ``ids`` that generation would have produced for this row alone.

    End = earliest of: first stop token (kept), first stop string completed, first
    top-level JSON value (``json_opener``) closed in ``prefill + text``. When ``pad_id``
    is not a stop token, padding marks a finished row and is dropped.
    """
    ids = [int(t) for t in ids]
    end = len(ids)
    stop = set(int(s) for s in stop_ids)
    for i, t in enumerate(ids):
        if t in stop:
            end = i + 1
            break
        if pad_id is not None and t == pad_id and pad_id not in stop:
            end = i
            break
    ids = ids[:end]

    def dec(k: int) -> str:
        return tokenizer.decode(ids[:k], skip_special_tokens=True)

    if stop_strings:
        k = _first_true(len(ids), lambda k: any(s in dec(k) for s in stop_strings))
        ids = ids[: min(k, len(ids))]
    if json_opener:
        k = _first_true(len(ids), lambda k: find_first_top_level(prefill + dec(k), json_opener) is not None)
        ids = ids[: min(k, len(ids))]
    return ids


class BatchJsonComplete:
    """Batch-aware: per-row bool once the first top-level JSON value closed (HF ≥ 4.39 API)."""

    def __init__(self, tokenizer: Any, prompt_len: int, prefills: Sequence[str], opener: str = "{") -> None:
        self.tokenizer = tokenizer
        self.prompt_len = int(prompt_len)
        self.prefills = list(prefills)
        self.opener = opener
        self._done: set = set()

    def __call__(self, input_ids: torch.LongTensor, scores: Any, **kwargs: Any) -> torch.BoolTensor:
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if input_ids.shape[-1] <= self.prompt_len:
            return done
        for i in range(input_ids.shape[0]):
            if i not in self._done:  # a closed object stays closed: never re-decode finished rows
                txt = self.prefills[i] + self.tokenizer.decode(input_ids[i, self.prompt_len:], skip_special_tokens=True)
                if find_first_top_level(txt, self.opener) is not None:
                    self._done.add(i)
            done[i] = i in self._done
        return done


def sampling_kwargs(gen: GenerationConfig) -> Dict[str, Any]:
    if gen.do_sample:
        return {"do_sample": True, "temperature": max(float(gen.temperature), 1e-5), "top_p": float(gen.top_p),
                "top_k": int(gen.top_k or 0), "repetition_penalty": float(gen.repetition_penalty)}
    return {"do_sample": False, "temperature": None, "top_p": None, "top_k": None,
            "repetition_penalty": float(gen.repetition_penalty)}


@contextlib.contextmanager
def _extra_generate_kwargs(engine: Any, extra: Dict[str, Any]) -> Iterator[None]:
    old = getattr(engine, "_extra_generate_kwargs", None)
    engine._extra_generate_kwargs = {**(old or {}), **extra}
    try:
        yield
    finally:
        engine._extra_generate_kwargs = old


def _cut_kwargs(engine: Any, gen: GenerationConfig) -> Dict[str, Any]:
    return {"stop_ids": stop_token_ids(engine, gen), "pad_id": engine.tokenizer.pad_token_id,
            "stop_strings": gen.stop_strings,
            "json_opener": "{" if gen.stop_on_complete_json_object else ("[" if gen.stop_on_complete_json_array else None)}


@torch.inference_mode()
def sample_actions(engine: Any, contexts: Sequence[ContextLike], gen: GenerationConfig, *,
                   depth: Optional[int] = None, batch_size: int = 32, batched: bool = True,
                   max_batch_tokens: Optional[int] = None) -> List[SampledAction]:
    """Sample one action per context. Output order = input order.

    A generate() chunk holds at most ``batch_size`` rows and, if set, at most
    ``max_batch_tokens`` padded tokens (prompt + max_new_tokens), which bounds the KV cache.
    """
    if gen.constrained_decoding:
        raise ValueError("constrained decoding is OFF for RL (01 §4.3)")
    if not contexts:
        return []
    if not batched:
        return [_sample_one(engine, c, gen, depth) for c in contexts]
    tok = engine.tokenizer
    rendered = [engine.render_prompt(c) for c in contexts]
    prompt_ids = [tok(t)["input_ids"] for t, _ in rendered]
    prefills = [ctx.prefill or "" for _, ctx in rendered]
    order = sorted(range(len(contexts)), key=lambda i: len(prompt_ids[i]))  # less padding
    out: List[Optional[SampledAction]] = [None] * len(contexts)
    pad = tok.pad_token_id
    stop_ids = stop_token_ids(engine, gen)
    cut_kw = _cut_kwargs(engine, gen)
    chunks: List[List[int]] = []
    for i in order:  # ascending length: the newest row is always the longest of its chunk
        cur = chunks[-1] if chunks else None
        size = len(prompt_ids[i]) + gen.max_new_tokens
        if (cur is None or len(cur) >= max(1, batch_size)
                or (max_batch_tokens and size * (len(cur) + 1) > max_batch_tokens)):
            chunks.append([i])
        else:
            cur.append(i)
    for idx in chunks:
        L = max(len(prompt_ids[i]) for i in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):  # left padding for generation
            p = prompt_ids[i]
            ids[r, L - len(p):] = torch.tensor(p)
            mask[r, L - len(p):] = 1
        ids, mask = ids.to(engine.device), mask.to(engine.device)
        kw: Dict[str, Any] = {"max_new_tokens": gen.max_new_tokens, "pad_token_id": pad,
                              "eos_token_id": stop_ids if len(stop_ids) > 1 else stop_ids[0], "use_cache": True,
                              **sampling_kwargs(gen)}
        if gen.stop_strings:
            kw["stop_strings"] = list(gen.stop_strings)
            kw["tokenizer"] = tok
        if gen.stop_on_complete_json_object or gen.stop_on_complete_json_array:
            from transformers import StoppingCriteriaList

            opener = "{" if gen.stop_on_complete_json_object else "["
            kw["stopping_criteria"] = StoppingCriteriaList(
                [BatchJsonComplete(tok, L, [prefills[i] for i in idx], opener)])
        scope = getattr(engine, "_batched_generation_scope", contextlib.nullcontext)
        with engine._depth_scope(depth) as used_depth, scope():
            if str(engine.device).startswith("cuda"):
                torch.cuda.synchronize(engine.device)
            t0 = time.perf_counter()
            gen_out = engine.model.generate(input_ids=ids, attention_mask=mask, **kw)
            if str(engine.device).startswith("cuda"):
                torch.cuda.synchronize(engine.device)
            dt = time.perf_counter() - t0
        new = gen_out[:, L:].tolist()
        for r, i in enumerate(idx):
            a = cut_action(new[r], tok, prefill=prefills[i], **cut_kw)
            out[i] = SampledAction(
                prompt_ids=prompt_ids[i], action_ids=a, text=tok.decode(a, skip_special_tokens=True),
                prompt_tokens=len(prompt_ids[i]), generated_tokens=len(a), depth=int(used_depth),
                flops=float(engine.estimate_flops(len(prompt_ids[i]), len(a), used_depth)),
                latency_s=dt / len(idx), meta={"chunk_size": len(idx), "chunk_latency_s": dt})
    return out  # type: ignore[return-value]


def _sample_one(engine: Any, context: ContextLike, gen: GenerationConfig, depth: Optional[int]) -> SampledAction:
    # use_cache=True: the RL policy sets config.use_cache=False (gradient checkpointing),
    # which would otherwise make every generated token re-encode the whole prompt.
    extra = {"use_cache": True, **({"top_k": int(gen.top_k or 0)} if gen.do_sample else {})}
    with _extra_generate_kwargs(engine, extra):
        res = engine.generate(as_context(context), gen, depth=depth)
    p = engine.encode_prompt(context)
    a = cut_action(res.raw_ids or [], engine.tokenizer, prefill=res.prefill, **_cut_kwargs(engine, gen))
    return SampledAction(
        prompt_ids=p, action_ids=a, text=engine.tokenizer.decode(a, skip_special_tokens=True),
        prompt_tokens=len(p), generated_tokens=len(a), depth=int(res.depth),
        flops=float(engine.estimate_flops(len(p), len(a), res.depth)), latency_s=res.latency_s,
        meta={"realized_loops": res.realized_loops})
