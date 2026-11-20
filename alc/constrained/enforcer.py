"""Build Transformers ``prefix_allowed_tokens_fn`` from a JSON Schema.

Library: ``lm-format-enforcer`` (character-level JSON schema FSM → token mask).
Chosen over Outlines wrappers because it plugs into existing
``model.generate(**kwargs)`` without re-wrapping Ouro's ``trust_remote_code``
model, and works with ``transformers==4.57.1``.

IMPORTANT: Each ``generate()`` call needs a **fresh** TokenEnforcer. The enforcer
caches prompt/prefix states; reusing one across samples breaks masking.
We only cache tokenizer preprocessing + compiled schema parsers.
"""

from __future__ import annotations

import importlib.metadata as metadata
from typing import Any, Callable, Dict, List

def library_info() -> Dict[str, str]:
    try:
        ver = metadata.version("lm-format-enforcer")
    except metadata.PackageNotFoundError:
        ver = "not_installed"
    return {
        "library": "lm-format-enforcer",
        "version": ver,
        "integration": "transformers.prefix_allowed_tokens_fn",
        "mechanism": "JsonSchemaParser token masking (true constrained decoding)",
    }


def _require_lmfe():
    try:
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import (
            build_token_enforcer_tokenizer_data,
            build_transformers_prefix_allowed_tokens_fn,
        )
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "constrained_decoding requires lm-format-enforcer. "
            "Install with: pip install lm-format-enforcer"
        ) from e
    return (
        JsonSchemaParser,
        build_token_enforcer_tokenizer_data,
        build_transformers_prefix_allowed_tokens_fn,
    )


_TOKENIZER_DATA_CACHE: Dict[str, Any] = {}


def _tokenizer_key(tokenizer: Any) -> str:
    return (
        f"{getattr(tokenizer, 'name_or_path', type(tokenizer).__name__)}:"
        f"{getattr(tokenizer, 'vocab_size', '?')}"
    )


def build_prefix_allowed_tokens_fn(
    tokenizer: Any,
    json_schema: Dict[str, Any],
) -> Callable[[int, Any], List[int]]:
    """Return a fresh ``prefix_allowed_tokens_fn`` for one ``model.generate`` call.

    ``json_schema`` may be a normal JSON Schema, or a Sokoban plain-action marker
    from :func:`alc.constrained.schemas.sokoban_action_schema` (``_alc_kind``).
    """
    JsonSchemaParser, build_tok_data, build_fn = _require_lmfe()
    tok_key = _tokenizer_key(tokenizer)
    if tok_key not in _TOKENIZER_DATA_CACHE:
        _TOKENIZER_DATA_CACHE[tok_key] = build_tok_data(tokenizer)
    # Fresh parser + enforcer every call (both hold mutable prefix state).
    if json_schema.get("_alc_kind") == "sokoban_action":
        from lmformatenforcer import RegexParser

        pattern = json_schema.get("pattern") or r"(Up|Down|Left|Right)"
        parser = RegexParser(pattern)
    else:
        parser = JsonSchemaParser(json_schema)
    return build_fn(_TOKENIZER_DATA_CACHE[tok_key], parser)


def clear_prefix_fn_cache() -> None:
    _TOKENIZER_DATA_CACHE.clear()
