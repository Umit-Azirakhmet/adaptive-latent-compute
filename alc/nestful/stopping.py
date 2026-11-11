"""Generation stopping criteria for NESTful official JSON-list outputs.

Stops when a top-level JSON array is complete. Unlike ``stop_strings=[']']``,
this does not halt on ``]`` characters inside nested lists/strings.
"""

from __future__ import annotations

from typing import Optional

import torch
from transformers import StoppingCriteria


class JsonArrayCompleteCriteria(StoppingCriteria):
    """Stop after the first top-level JSON array in the generated suffix closes."""

    def __init__(self, tokenizer, prompt_length: int, check_every: int = 8):
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)
        # Decoding every token is too slow for Ouro; check periodically.
        self.check_every = max(1, int(check_every))

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_len = int(input_ids.shape[-1] - self.prompt_length)
        if gen_len <= 0:
            return False
        # Always check the final few lengths; otherwise every N tokens.
        if gen_len >= self.check_every and (gen_len % self.check_every) != 0:
            return False
        gen_ids = input_ids[0, self.prompt_length :]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return _top_level_array_complete(text)


def _top_level_array_complete(text: str) -> bool:
    start = text.find("[")
    if start < 0:
        return False
    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(text[start:], start=start):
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
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                # Require the array to be the primary payload (allow trailing whitespace only).
                trailing = text[i + 1 :].strip()
                return trailing == ""
        elif ch == "{" and depth == 0:
            # Started an object instead of an array.
            return False
    return False


def make_json_array_stopping_criteria(tokenizer, prompt_length: int):
    return [JsonArrayCompleteCriteria(tokenizer, prompt_length)]
