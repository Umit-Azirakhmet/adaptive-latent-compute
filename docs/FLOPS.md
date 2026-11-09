# FLOPs methodology (Task A)

## Labels

Each JSONL `compute` object includes:

| Field | Meaning |
| --- | --- |
| `flops_kind` | `estimate` (always) or `measured` (only if a profiler counter is available) |
| `flops_estimate` | Analytical estimate (see below) |
| `flops_measured` | Optional CUDA profiler FLOP counter; usually `null` on consumer GPUs |
| `latency_s` | Wall-clock generate latency (CUDA synchronized) |
| `flops_methodology` | Short string documenting the formula |

## Analytical estimate

For Ouro-1.4B, unique parameters are weight-tied across recurrent depth. Reported
parameter count \(N \approx 1.4\times 10^9\) corresponds to one shared stack. At
fixed depth \(d\) (with \(d_{\max}=4\)):

\[
\mathrm{FLOPs} \approx 2 \cdot N \cdot \frac{d}{d_{\max}} \cdot T
\]

where \(T\) is tokens processed in the generate call
(`prompt_tokens + generated_tokens`). This follows the common dense-transformer
\(2ND\) heuristic scaled by relative recurrent depth.

This is an **estimate**, not a hardware counter. Depth verification primarily
uses synchronized wall-clock latency monotonicity across \(d\in\{1,2,3,4\}\).

## Measured FLOPs

When `torch.profiler` reports CUDA FLOP counters on the active kernels, they
are stored in `flops_measured` and `flops_kind` becomes `measured`. Otherwise
Task A logs `flops_kind=estimate` and keeps latency as the empirical compute
proxy.
