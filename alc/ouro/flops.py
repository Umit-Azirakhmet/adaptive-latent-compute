"""FLOPs accounting for Ouro recurrent-depth inference.

Methodology
-----------
1. **Measured (preferred when available):** CUDA event wall-time latency per
   generate call, plus optional ``torch.profiler`` CUDA FLOP counters when the
   profiler reports them for the device/kernel set in use.
2. **Analytical estimate (always logged):** For a decoder-only Transformer with
   shared recurrent stack of ``L`` layers applied ``d`` times per token:

       FLOPs ≈ 2 * N_active * T_forward

   where ``N_active ≈ d * (N_params / d_max)`` for weight-tied LoopLMs whose
   reported parameter count already folds in one copy of the shared stack, and
   ``T_forward`` is the number of tokens processed in the forward passes of
   generation (prompt tokens once + approximately one forward per new token).

   More precisely for Ouro-1.4B (HF card: 24 layers, hidden 2048, vocab 49152,
   recurrent steps up to 4):

       N_unique ≈ 1.4e9  (unique trainable weights; stack shared across depth)
       effective_layer_passes = d * L
       vs baseline_at_d_max = d_max * L
       scale = d / d_max
       estimated_forward_flops ≈ 2 * N_unique * scale * tokens_processed

   This is an **estimate**, labeled ``flops_kind="estimate"``. Measured profiler
   totals use ``flops_kind="measured"``. Latency is always wall-clock and is not
   converted into FLOPs unless profiler counters are present.

References: ByteDance/Ouro-1.4B model card (`total_ut_steps`); Kaplan et al.
scaling laws FLOP≈2ND heuristic for dense transformers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


OURO_1_4B_UNIQUE_PARAMS = 1.4e9
OURO_DEFAULT_D_MAX = 4


@dataclass
class ComputeInfo:
    depth: int
    d_max: int = OURO_DEFAULT_D_MAX
    unique_params: float = OURO_1_4B_UNIQUE_PARAMS
    prompt_tokens: int = 0
    generated_tokens: int = 0
    latency_s: float = 0.0
    flops_estimate: Optional[float] = None
    flops_measured: Optional[float] = None
    flops_kind: str = "estimate"
    flops_methodology: str = (
        "estimate: 2 * unique_params * (depth/d_max) * tokens_processed; "
        "tokens_processed ≈ prompt_tokens + generated_tokens (causal generate)"
    )
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def estimate_ouro_flops(
    depth: int,
    prompt_tokens: int,
    generated_tokens: int,
    *,
    unique_params: float = OURO_1_4B_UNIQUE_PARAMS,
    d_max: int = OURO_DEFAULT_D_MAX,
) -> float:
    """Analytical FLOP estimate for one generate call at fixed recurrent depth."""
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    tokens_processed = max(0, prompt_tokens) + max(0, generated_tokens)
    scale = float(depth) / float(d_max)
    return 2.0 * unique_params * scale * float(tokens_processed)


def build_compute_info(
    depth: int,
    prompt_tokens: int,
    generated_tokens: int,
    latency_s: float,
    *,
    flops_measured: Optional[float] = None,
    unique_params: float = OURO_1_4B_UNIQUE_PARAMS,
    d_max: int = OURO_DEFAULT_D_MAX,
    notes: str = "",
) -> ComputeInfo:
    est = estimate_ouro_flops(
        depth,
        prompt_tokens,
        generated_tokens,
        unique_params=unique_params,
        d_max=d_max,
    )
    kind = "measured" if flops_measured is not None else "estimate"
    return ComputeInfo(
        depth=depth,
        d_max=d_max,
        unique_params=unique_params,
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        latency_s=latency_s,
        flops_estimate=est,
        flops_measured=flops_measured,
        flops_kind=kind,
        notes=notes,
    )
