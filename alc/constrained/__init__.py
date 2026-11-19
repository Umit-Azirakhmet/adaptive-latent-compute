"""Optional true constrained decoding (token masking).

Uses ``lm-format-enforcer`` via Transformers ``prefix_allowed_tokens_fn``.
Verified with ``transformers==4.57.1`` + Ouro-1.4B (``trust_remote_code``).

* NESTful: JSON schemas (official array / interactive turn).
* Sokoban: plain ``Up|Down|Left|Right`` after ``<answer>`` prefill
  (:func:`sokoban_action_schema`, used for RQ1 secondary view).
"""

from alc.constrained.enforcer import build_prefix_allowed_tokens_fn, library_info
from alc.constrained.schemas import (
    interactive_turn_schema,
    official_tool_call_array_schema,
    sokoban_action_schema,
)

__all__ = [
    "build_prefix_allowed_tokens_fn",
    "library_info",
    "interactive_turn_schema",
    "official_tool_call_array_schema",
    "sokoban_action_schema",
]
