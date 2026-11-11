"""Build Transformers ``prefix_allowed_tokens_fn`` from a JSON Schema.

Library: ``lm-format-enforcer`` (character-level JSON schema FSM → token mask).
Chosen over Outlines wrappers because it plugs into existing
``model.generate(**kwargs)`` without re-wrapping Ouro's ``trust_remote_code``
model, and works with ``transformers==4.57.1``.
"""

from __future__ import annotations

import importlib.metadata as metadata
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional

from alc.constrained.schemas import schema_fingerprint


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
            build_transformers_prefix_allowed_tokens_fn,
        )
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "constrained_decoding requires lm-format-enforcer. "
            "Install with: pip install lm-format-enforcer"
        ) from e
    return JsonSchemaParser, build_transformers_prefix_allowed_tokens_fn


# Cache by (tokenizer id, schema fingerprint). Tokenizer object identity is
# unstable across reloads, so we key on vocab size + name.
_PREFIX_FN_CACHE: Dict[str, Callable] = {}


def build_prefix_allowed_tokens_fn(
    tokenizer: Any,
    json_schema: Dict[str, Any],
) -> Callable[[int, Any], List[int]]:
    """Return a ``prefix_allowed_tokens_fn`` for ``model.generate``."""
    JsonSchemaParser, build_fn = _require_lmfe()
    tok_key = (
        f"{getattr(tokenizer, 'name_or_path', type(tokenizer).__name__)}:"
        f"{getattr(tokenizer, 'vocab_size', '?')}"
    )
    key = tok_key + "|" + schema_fingerprint(json_schema)
    if key not in _PREFIX_FN_CACHE:
        parser = JsonSchemaParser(json_schema)
        _PREFIX_FN_CACHE[key] = build_fn(tokenizer, parser)
    return _PREFIX_FN_CACHE[key]


def clear_prefix_fn_cache() -> None:
    _PREFIX_FN_CACHE.clear()
