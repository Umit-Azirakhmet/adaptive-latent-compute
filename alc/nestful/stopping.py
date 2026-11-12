"""Generation stopping criteria for JSON outputs (NESTful official arrays / interactive objects).

Stops once the **first top-level** JSON array (or object) closes, regardless of what
follows it. Unlike ``stop_strings=[']']`` this does not halt on ``]`` inside nested lists
or strings.

Fixes vs Task A (see ``experiments/common_setup/report/VERIFY.md``):

* text after the closing ``]`` no longer prevents stopping (the criterion only checks
  every ``check_every`` tokens, so it usually overshoots by a few tokens);
* the assistant **prefill** (official path prefills ``[``) is part of the scanned text —
  previously only the generated suffix was scanned, which never contains the opening
  bracket, so the stopper never fired.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from transformers import StoppingCriteria


def find_first_top_level(text: str, opener: str = "[") -> Optional[Tuple[int, int]]:
    """Return ``(start, end_exclusive)`` of the first complete top-level JSON value that
    starts with ``opener`` (``"["`` or ``"{"``), or ``None`` if none has closed yet.

    "Top-level" means the opener appears at nesting depth 0 outside any string. Any
    other top-level value seen first (e.g. an object when looking for an array) is
    skipped over, so prose before the payload does not block detection.
    """
    closer = {"[": "]", "{": "}"}[opener]
    depth = 0
    in_string = False
    escape = False
    start = -1
    for i, ch in enumerate(text):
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
        elif ch in "[{":
            if depth == 0 and ch == opener:
                start = i
            depth += 1
        elif ch in "]}":
            if depth == 0:
                continue  # stray closer in prose
            depth -= 1
            if depth == 0 and start >= 0 and ch == closer:
                return start, i + 1
    return None


def _top_level_array_complete(text: str) -> bool:
    """Backward-compatible helper: has the first top-level JSON array closed?"""
    return find_first_top_level(text, "[") is not None


class _JsonCompleteCriteria(StoppingCriteria):
    opener = "["

    def __init__(self, tokenizer, prompt_length: int, check_every: int = 4, prefix: str = ""):
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)
        # Decoding every token is slow for long outputs; check periodically.
        self.check_every = max(1, int(check_every))
        self.prefix = prefix or ""

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_len = int(input_ids.shape[-1] - self.prompt_length)
        if gen_len <= 0 or (gen_len % self.check_every) != 0:
            return False
        text = self.prefix + self.tokenizer.decode(input_ids[0, self.prompt_length :], skip_special_tokens=True)
        return find_first_top_level(text, self.opener) is not None


class JsonArrayCompleteCriteria(_JsonCompleteCriteria):
    """Stop after the first top-level JSON array in ``prefix + generated`` closes."""

    opener = "["


class JsonObjectCompleteCriteria(_JsonCompleteCriteria):
    """Stop after the first top-level JSON object in ``prefix + generated`` closes."""

    opener = "{"


def make_json_array_stopping_criteria(tokenizer, prompt_length: int, prefix: str = "") -> List[StoppingCriteria]:
    return [JsonArrayCompleteCriteria(tokenizer, prompt_length, prefix=prefix)]


def make_json_object_stopping_criteria(tokenizer, prompt_length: int, prefix: str = "") -> List[StoppingCriteria]:
    return [JsonObjectCompleteCriteria(tokenizer, prompt_length, prefix=prefix)]


def truncate_to_first_top_level(text: str, opener: str = "[") -> str:
    """Cut ``text`` right after the first closed top-level value (what a perfect stop
    would have produced). Returns ``text`` unchanged when nothing has closed."""
    span = find_first_top_level(text, opener)
    return text if span is None else text[: span[1]]
