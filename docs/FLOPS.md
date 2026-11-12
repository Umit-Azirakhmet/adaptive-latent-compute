# FLOPs methodology (fixed in Stage 0)

See `01_common_setup.md` §8 and `alc/ouro/flops.py`.

| Field | Meaning |
| --- | --- |
| `flops_kind` | `estimate` (always; no hardware FLOP counters on this path) |
| `flops_estimate` | `2·P_block·d·(prefill_tokens + generated_tokens) + 2·P_head·generated_tokens` |
| `p_block`, `p_head` | parameter counts read from the loaded weights |
| `depth` / `executed_depth` | realized depth (defines the action; C_compute) / loops actually run |
| `c_compute_turn` | `d / d_max` for Ouro (token-weighted over an episode = C_compute); `null` for Qwen |
| `latency_s` | CUDA-synchronized wall clock; compare only within one GPU type |

Counts from the local checkpoints:

| Model | P_block | P_head | d |
| --- | ---: | ---: | --- |
| Ouro-1.4B | 1,233,324,032 (24 layers + final norm, shared across loops) | 100,663,296 | 1..4 |
| Qwen3-1.7B-Base | 1,409,410,048 (28 layers + final norm) | 311,164,928 (tied) | 1 |

The Task A formula `2·N·(d/d_max)·T` made depth 4 cost a single pass (4× too low). Prefill
counts because the history is re-encoded every turn, which dominates multi-turn cost.
In Ouro's HF exit-gate mode all loops still run; FLOPs use the executed loops and the
realized (selected) loop is logged separately.
