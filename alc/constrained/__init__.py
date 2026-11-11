"""Optional true constrained decoding (token masking) for NESTful.

Uses ``lm-format-enforcer`` via Transformers ``prefix_allowed_tokens_fn``.
Verified with ``transformers==4.57.1`` + Ouro-1.4B (``trust_remote_code``).

Sokoban is intentionally not constrained here: after prompt/prefill fixes the
valid-action rate is already 100% at depths ≥2 (see ``docs/SOKOBAN_DIAGNOSIS.md``).
"""

from alc.constrained.enforcer import build_prefix_allowed_tokens_fn, library_info
from alc.constrained.schemas import (
    interactive_turn_schema,
    official_tool_call_array_schema,
)

__all__ = [
    "build_prefix_allowed_tokens_fn",
    "library_info",
    "interactive_turn_schema",
    "official_tool_call_array_schema",
]
