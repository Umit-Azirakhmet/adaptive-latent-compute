"""Compute accounting (01_common_setup §8). Shared by Ouro and Qwen.

(a) Normalised compute (the proposal's metric; Ouro only)::

    C_compute(τ) = Σ_t d_t · n_t / (d_max · Σ_t n_t),  d_max = 4,  n_t = generated tokens in turn t

(b) Approximate FLOPs, comparable across models::

    FLOPs ≈ 2 · P_block · d · (prefill_tokens + generated_tokens) + 2 · P_head · generated_tokens

* Ouro: ``P_block`` = parameters of the shared 24-layer block (+ final norm), applied
  ``d`` times per token. ``P_head`` = LM head.
* Qwen: ``P_block`` = all non-embedding, non-head parameters, ``d = 1``.
* Counts are read from the loaded weights (:func:`count_params`). The constants below
  are those counts (measured 2026-11-11 from the local checkpoints) and are only used
  when no model is at hand (unit tests, offline analysis).
* The embedding lookup has no matmul and is excluded; the LM head is applied only to
  generated positions (prefill needs logits for the last position only).

The previous Task A formula ``2·N·(d/d_max)·T`` was 4× too low (it made depth 4 cost a
single pass). Results stay labelled ``flops_kind="estimate"``; latency is logged
separately as the empirical proxy and only compared within one GPU type.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Sequence

# Measured from the loaded bf16 checkpoints (sum of parameter numels).
OURO_P_BLOCK = 1_233_321_984 + 2_048          # 24 decoder layers + final RMSNorm
OURO_P_HEAD = 100_663_296                     # lm_head (49152 × 2048), untied
QWEN_P_BLOCK = 1_409_408_000 + 2_048          # 28 decoder layers + final RMSNorm
QWEN_P_HEAD = 311_164_928                     # lm_head (151936 × 2048), tied to embeddings
OURO_DEFAULT_D_MAX = 4
# Kept for backward compatibility with Task A imports; no longer used in the formula.
OURO_1_4B_UNIQUE_PARAMS = 1_434_652_673

FLOPS_METHODOLOGY = (
    "estimate: 2*P_block*depth*(prefill_tokens+generated_tokens) + 2*P_head*generated_tokens; "
    "P_block/P_head from loaded weights (01_common_setup §8)"
)


@dataclass(frozen=True)
class ParamCounts:
    block: int
    head: int
    embed: int
    other: int
    total_unique: int

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


def count_params(model: Any) -> ParamCounts:
    """Split a HF causal LM's parameters into block / head / embedding / other.

    Works for Ouro (``model.model.{layers,norm,embed_tokens,early_exit_gate}``) and Qwen.
    Accepts a PEFT-wrapped model (LoRA params are counted in ``other``: they are
    merged for inference and don't change the FLOPs of the base matmuls materially).
    """
    base = model
    while hasattr(base, "get_base_model") and base is not getattr(base, "get_base_model")():
        base = base.get_base_model()
    inner = base.model

    def n(mod: Any) -> int:
        return sum(p.numel() for name, p in mod.named_parameters() if "lora_" not in name)

    block = n(inner.layers) + n(inner.norm)
    head = int(base.lm_head.weight.numel())
    embed = int(inner.embed_tokens.weight.numel())
    total_unique = sum(p.numel() for p in {id(p): p for p in base.parameters()}.values())
    tied = base.lm_head.weight.data_ptr() == inner.embed_tokens.weight.data_ptr()
    other = total_unique - block - embed - (0 if tied else head)
    return ParamCounts(block=block, head=head, embed=embed, other=int(other), total_unique=int(total_unique))


def estimate_flops(
    p_block: float,
    p_head: float,
    depth: int,
    prefill_tokens: int,
    generated_tokens: int,
) -> float:
    """§8 (b): ``2·P_block·d·(prefill+generated) + 2·P_head·generated``."""
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    prefill = max(0, int(prefill_tokens))
    gen = max(0, int(generated_tokens))
    return 2.0 * float(p_block) * depth * (prefill + gen) + 2.0 * float(p_head) * gen


def estimate_ouro_flops(
    depth: int,
    prompt_tokens: int,
    generated_tokens: int,
    *,
    p_block: float = OURO_P_BLOCK,
    p_head: float = OURO_P_HEAD,
    **_legacy: Any,
) -> float:
    """Ouro FLOPs for one generate call at depth ``depth`` (fixed formula)."""
    return estimate_flops(p_block, p_head, depth, prompt_tokens, generated_tokens)


def c_compute(depths: Sequence[int], generated_tokens: Sequence[int], d_max: int = OURO_DEFAULT_D_MAX) -> Optional[float]:
    """§8 (a) episode-level C_compute (token-weighted mean depth / d_max). None if no tokens."""
    total = sum(int(n) for n in generated_tokens)
    if total == 0:
        return None
    return sum(int(d) * int(n) for d, n in zip(depths, generated_tokens)) / (d_max * total)


@dataclass
class ComputeInfo:
    depth: int
    d_max: int = OURO_DEFAULT_D_MAX
    p_block: float = OURO_P_BLOCK
    p_head: float = OURO_P_HEAD
    prompt_tokens: int = 0
    generated_tokens: int = 0
    latency_s: float = 0.0
    flops_estimate: Optional[float] = None
    flops_measured: Optional[float] = None
    flops_kind: str = "estimate"
    flops_methodology: str = FLOPS_METHODOLOGY
    c_compute_turn: Optional[float] = None
    executed_depth: Optional[int] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_compute_info(
    depth: int,
    prompt_tokens: int,
    generated_tokens: int,
    latency_s: float,
    *,
    flops_measured: Optional[float] = None,
    p_block: float = OURO_P_BLOCK,
    p_head: float = OURO_P_HEAD,
    d_max: int = OURO_DEFAULT_D_MAX,
    executed_depth: Optional[int] = None,
    notes: str = "",
    **_legacy: Any,
) -> ComputeInfo:
    """Per-call compute record.

    ``depth`` is the depth that defines the action (realized depth; d_t in C_compute).
    ``executed_depth`` is the number of loops actually run when it differs (Ouro HF gate
    mode runs all loops and only *selects* the exit), and is what FLOPs use.
    ``d_max=1`` (dense) disables ``c_compute_turn``.
    """
    run_depth = executed_depth if executed_depth is not None else depth
    est = estimate_flops(p_block, p_head, max(1, int(round(run_depth))), prompt_tokens, generated_tokens)
    return ComputeInfo(
        depth=depth,
        d_max=d_max,
        p_block=p_block,
        p_head=p_head,
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        latency_s=latency_s,
        flops_estimate=est,
        flops_measured=flops_measured,
        flops_kind="measured" if flops_measured is not None else "estimate",
        c_compute_turn=(float(depth) / d_max) if d_max > 1 else None,
        executed_depth=run_depth,
        notes=notes,
    )
