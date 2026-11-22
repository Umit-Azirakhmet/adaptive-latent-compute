"""NESTful interactive protocol as an :class:`alc.interfaces.env.Environment`.

Same protocol and prompts as :func:`alc.nestful.interactive.run_interactive_episode`
(Task A): one compact JSON object per turn — a tool call executed for real via the
upstream ``executable_functions`` (``$var_k.field$`` references resolved) or
``{"final_answer": …}`` (only after ≥1 successful tool call). Max 128 new tokens per turn
(01 §4.2), stop at the first complete JSON object or ``<|im_end|>``. Max turns = gold
length + 3. Metric family ``nestful_interactive`` (never mixed with ``nestful_official``).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

from alc.checker.nestful import NestfulChecker, NestfulState
from alc.interfaces.policy import Context, GenerationConfig
from alc.nestful.format_utils import parse_interactive_object
from alc.nestful.interactive import build_interactive_messages, sanitize_feedback
from alc.nestful.official_eval import NestfulSample
from alc.nestful.replay import difficulty_bucket, max_turns_for

MAX_NEW_TOKENS = 128
METRIC_FAMILY = "nestful_interactive"


class NestfulInteractiveTask:
    name = "nestful_interactive"

    def __init__(self, samples: Optional[Dict[str, NestfulSample]] = None, *, max_new_tokens: int = MAX_NEW_TOKENS,
                 checker: Optional[NestfulChecker] = None) -> None:
        if samples is None:
            from alc.splits import _all_nestful

            samples = _all_nestful()
        self.samples = samples
        self._ids = sorted(samples)
        self.max_new_tokens = max_new_tokens
        self.checker = checker or NestfulChecker()
        self.turn = 0
        self.max_turns = 0
        self.instance_id = ""
        self.difficulty: Optional[str] = None

    def reset(self, seed: Union[int, str], difficulty: Optional[str] = None) -> str:
        """``seed``: a sample_id (or an int index into the sorted ids). ``difficulty`` is
        informational (the bucket follows from the instance)."""
        sid = seed if isinstance(seed, str) else self._ids[int(seed)]
        self.sample = self.samples[sid]
        self.state: NestfulState = self.checker.initial_state(self.sample)
        self.instance_id = sid
        n = len(self.sample.gold_output)
        self.difficulty = difficulty_bucket(n)
        self.max_turns = max_turns_for(n)
        self.turn = 0
        self.success = False
        self.done = False
        return self.sample.query

    def context(self) -> Context:
        msgs = build_interactive_messages(self.sample, self.state.history)
        return Context(messages=msgs, obs_text=msgs[-1]["content"])

    def gen_config(self) -> GenerationConfig:
        return GenerationConfig(max_new_tokens=self.max_new_tokens, do_sample=False, temperature=0.0,
                                stop_on_complete_json_object=True, stop_on_turn_end=True)

    def current_turn_type(self) -> str:
        return self.state.turn_type()

    def step(self, action_text: str):
        if self.done:
            raise RuntimeError("episode is done; call reset()")
        kind, parsed = parse_interactive_object(action_text)
        action: Any = parsed if parsed is not None else {"raw": action_text}
        s = self.checker.apply(self.state, action, raw_text=action_text)
        self.turn += 1
        self.success = s["success"]
        self.done = s["done"] or self.turn >= self.max_turns
        feedback = sanitize_feedback(s["feedback"])  # printable (huge ints -> placeholder)
        info: Dict[str, Any] = {
            "valid": s["valid"], "success": s["success"], "turn_type": s["turn_type"], "correct": s["correct"],
            "kind": s["kind"], "feedback": feedback, "expected": s["expected"], "action": action,
            "difficulty": self.difficulty, "metric_family": METRIC_FAMILY,
        }
        obs = str(feedback)
        return obs, float(s["reward"]), self.done, info
