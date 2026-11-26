"""RQ3 compute accounting on top of ``alc/ouro/flops.py`` (01_common_setup §8, RQ3 spec §4).

* ``C_compute`` (generated tokens only): Σ_t (loops of each token) / (d_max · Σ_t n_t). For fixed depth a
  turn's tokens all use d_t loops (= :func:`alc.ouro.flops.c_compute`); in gate mode each token uses its
  realized exit loop.
* FLOPs: the turn's generation FLOPs (prefill + generated, at the **executed** depth: 4 in gate mode) plus,
  for policies that read loop-1 features, the controller's loop-1 pass over the prompt
  (``2 · P_block · 1 · prompt_tokens``; no LM head except one position, ignored).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from alc.ouro.flops import OURO_DEFAULT_D_MAX, OURO_P_BLOCK, estimate_flops


def controller_flops(prompt_tokens: int, p_block: float = OURO_P_BLOCK) -> float:
    """FLOPs of the loop-1 feature pass over ``prompt_tokens`` (one loop, no generated tokens)."""
    return estimate_flops(p_block, 0.0, 1, int(prompt_tokens), 0)


def turn_loop_tokens(depth: float, generated_tokens: int, realized_loops: Optional[Sequence[int]] = None) -> float:
    """Σ over the turn's generated tokens of the loops that produced each token."""
    if realized_loops:
        rl = list(realized_loops)[: int(generated_tokens)]
        if len(rl) == int(generated_tokens):
            return float(sum(rl))
    return float(depth) * int(generated_tokens)


def episode_compute(turns: Sequence[Dict[str, Any]], d_max: int = OURO_DEFAULT_D_MAX) -> Dict[str, Optional[float]]:
    """Episode totals from per-turn dicts with keys ``depth, generated_tokens, prompt_tokens, flops_gen``
    and optional ``realized_loops``, ``flops_ctrl``, ``flops_search``."""
    n = sum(int(t["generated_tokens"]) for t in turns)
    lt = sum(turn_loop_tokens(t["depth"], t["generated_tokens"], t.get("realized_loops")) for t in turns)
    fg = sum(float(t.get("flops_gen") or 0.0) for t in turns)
    fc = sum(float(t.get("flops_ctrl") or 0.0) for t in turns)
    return {"C_compute": (lt / (d_max * n)) if n else None, "tokens_gen": float(n),
            "tokens_prefill": float(sum(int(t["prompt_tokens"]) for t in turns)),
            "mean_depth_token": (lt / n) if n else None,
            "mean_depth_turn": (sum(float(t["depth"]) for t in turns) / len(turns)) if turns else None,
            "flops_gen": fg, "flops_ctrl": fc, "flops_total": fg + fc,
            "flops_search": sum(float(t.get("flops_search") or 0.0) for t in turns)}
