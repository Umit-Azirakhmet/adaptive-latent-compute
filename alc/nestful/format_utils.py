"""Shared NESTful format checks (no silent repair of model outputs)."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Tuple


def strip_code_fences(text: str) -> str:
    return re.sub(r"```json|```", "", text).strip()


def parse_official_json_list(text: str) -> Tuple[bool, Optional[list], str]:
    """Return (ok, parsed_list_or_None, reason). Does not repair truncated JSON."""
    raw = strip_code_fences(text)
    if not raw:
        return False, None, "empty"
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        likely_trunc = raw.startswith("[") and not raw.rstrip().endswith("]")
        return False, None, "truncated" if likely_trunc else f"json_error:{e.msg}"
    if not isinstance(obj, list):
        return False, None, "not_list"
    # Upstream Hammer parser asserts len(pred_dict_list) > 0.
    if len(obj) == 0:
        return False, None, "empty_list"
    if not all(isinstance(x, dict) and "name" in x for x in obj):
        return False, None, "list_items_invalid"
    return True, obj, "ok"


def extract_first_json_object(text: str) -> Optional[str]:
    """Extract the first complete top-level ``{...}`` via brace matching.

    Ignores trailing chat leakage (e.g. ``\\nuser\\n...``) without repairing
    truncated / invalid JSON.
    """
    raw = strip_code_fences(text)
    start = raw.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(raw[start:], start=start):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return raw[start : i + 1]
    return None


def parse_interactive_object(text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Classify interactive turn text.

    Returns (kind, obj) where kind in
    {tool_call, final_answer, other, parse_error}.
    """
    blob = extract_first_json_object(text)
    if blob is None:
        return "parse_error", None
    try:
        obj = json.loads(blob)
    except Exception:
        return "parse_error", None
    if not isinstance(obj, dict):
        return "parse_error", None
    if "final_answer" in obj:
        return "final_answer", obj
    if "name" in obj and "arguments" in obj and "label" in obj:
        return "tool_call", obj
    if "name" in obj and "arguments" in obj:
        return "other", obj  # missing label
    return "other", obj
