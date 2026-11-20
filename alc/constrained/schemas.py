"""JSON Schemas for NESTful constrained decoding.

These schemas enforce **syntax only**:
  - official: a non-empty JSON array of tool-call objects
  - interactive: one tool-call object (name ∈ catalog) or optional final_answer

They do **not** encode gold tool sequences, argument values, or answers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence


def official_tool_call_array_schema() -> Dict[str, Any]:
    """Schema for NESTful official oneshot output (Hammer JSON list).

    Nested tool graphs are represented as multiple array elements with
    ``$var_k.field$`` string references inside free-form ``arguments`` objects.
    """
    return {
        "type": "array",
        "minItems": 1,
        "items": {
            "type": "object",
            "required": ["name", "arguments", "label"],
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "arguments": {"type": "object"},
                "label": {"type": "string", "minLength": 1},
            },
            "additionalProperties": True,
        },
    }


def interactive_turn_schema(
    tools: Sequence[Dict[str, Any]],
    *,
    allow_final: bool = True,
) -> Dict[str, Any]:
    """Schema for one interactive turn.

    When ``allow_final`` is False (no successful tool yet), only tool calls are
    permitted — matching the protocol that rejects premature ``final_answer``.
    Tool ``name`` is restricted to the sample catalog; argument values stay free.
    """
    names = sorted({str(t.get("name")) for t in tools if t.get("name")})
    if not names:
        names = ["unknown_tool"]

    tool_call: Dict[str, Any] = {
        "type": "object",
        "required": ["name", "arguments", "label"],
        "properties": {
            "name": {"type": "string", "enum": names},
            "arguments": {"type": "object"},
            "label": {"type": "string", "minLength": 1},
        },
        "additionalProperties": False,
    }
    if not allow_final:
        return tool_call

    # lm-format-enforcer rejects empty schemas (type=None). Enumerate JSON types.
    any_json_value: Dict[str, Any] = {
        "anyOf": [
            {"type": "number"},
            {"type": "integer"},
            {"type": "string"},
            {"type": "boolean"},
            {"type": "null"},
            {"type": "object"},
            {"type": "array"},
        ]
    }
    final_answer: Dict[str, Any] = {
        "type": "object",
        "required": ["final_answer"],
        "properties": {"final_answer": any_json_value},
        "additionalProperties": False,
    }
    return {"oneOf": [tool_call, final_answer]}


def sokoban_action_schema() -> Dict[str, Any]:
    """Plain-text action after ``<answer>`` prefill: one of Up/Down/Left/Right.

    Not a JSON schema — marked ``_alc_kind=sokoban_action`` so the enforcer uses a
    regex FSM (lm-format-enforcer ``RegexParser``) instead of ``JsonSchemaParser``.
    """
    return {
        "_alc_kind": "sokoban_action",
        "type": "string",
        "enum": ["Up", "Down", "Left", "Right"],
        "pattern": r"(Up|Down|Left|Right)",
    }


def schema_fingerprint(schema: Dict[str, Any]) -> str:
    """Stable string key for caching prefix fns."""
    import json

    return json.dumps(schema, sort_keys=True, separators=(",", ":"))
