"""NESTful per-turn checker, reference paths and perturbed (recovery) states (01 §5–6).

Correct action at a state = the **next gold call**: same function name and the same
arguments after resolving ``$var_k.field$`` references (the model's references against
the model's own executed results, the gold references against the gold replay), compared
per argument name (order-insensitive) with ``answers_match`` numeric tolerance. Labels
themselves are not compared, so a model that names its variables differently is still
correct. After all gold calls are done, the correct action is a final answer that
``answers_match`` the gold answer.

"Next gold call" = gold call number ``matched`` where ``matched`` counts the gold calls
the history has already reproduced; wrong or failed calls do not advance it.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from alc.interfaces.checker import PerturbedState, ReferenceStep
from alc.nestful.executor import execute_one_call, resolve_arg
from alc.nestful.interactive import answers_match
from alc.nestful.official_eval import NestfulSample
from alc.nestful.replay import GoldReplay, replay_gold
from alc.turns.labeler import PrevTurn, nestful_turn_type


def values_match(pred: Any, gold: Any) -> bool:
    """``answers_match`` extended recursively to lists/dicts; int/float compare numerically."""
    if isinstance(gold, dict) and isinstance(pred, dict):
        return pred.keys() == gold.keys() and all(values_match(pred[k], gold[k]) for k in gold)
    if isinstance(gold, (list, tuple)) and isinstance(pred, (list, tuple)):
        return len(pred) == len(gold) and all(values_match(p, g) for p, g in zip(pred, gold))
    if isinstance(gold, float) and isinstance(pred, int) and not isinstance(pred, bool):
        pred = float(pred)
    if isinstance(gold, int) and isinstance(pred, float) and not isinstance(gold, bool):
        return answers_match(pred, float(gold))
    return answers_match(pred, gold)


@dataclass
class NestfulState:
    """Interactive-episode state as seen by the checker / labeler."""

    sample: NestfulSample
    gold: GoldReplay
    matched: int = 0                                     # gold calls reproduced so far
    var_map: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # model's executed results
    history: List[Dict[str, Any]] = field(default_factory=list)       # [{"action", "feedback"}] (prompt format)
    results: List[Any] = field(default_factory=list)     # outputs of successful calls
    prev: Optional[PrevTurn] = None
    turn: int = 0

    @property
    def done_with_calls(self) -> bool:
        return self.matched >= len(self.sample.gold_output)

    def expected_action(self) -> Dict[str, Any]:
        if self.done_with_calls:
            return {"final_answer": self.sample.gold_answer}
        return self.sample.gold_output[self.matched]

    def turn_type(self) -> str:
        return nestful_turn_type(self.expected_action(), self.turn, self.prev, prior_results=self.results)


def _resolved_args(args: Dict[str, Any], var_map: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    try:
        return {k: resolve_arg(v, var_map) for k, v in args.items()}
    except Exception:
        return None


class NestfulChecker:
    """:class:`alc.interfaces.checker.Checker` for NESTful interactive."""

    def __init__(self) -> None:
        self._gold_cache: Dict[str, GoldReplay] = {}

    def gold(self, sample: NestfulSample) -> GoldReplay:
        if sample.sample_id not in self._gold_cache:
            self._gold_cache[sample.sample_id] = replay_gold(sample)
        return self._gold_cache[sample.sample_id]

    def initial_state(self, sample: NestfulSample) -> NestfulState:
        return NestfulState(sample=sample, gold=self.gold(sample))

    # --------------------------------------------------------------- checks
    def is_correct(self, state: NestfulState, action: Any, *, mode: str = "strict") -> bool:
        if not isinstance(action, dict):
            return False
        if "final_answer" in action:
            return state.done_with_calls and answers_match(action["final_answer"], state.sample.gold_answer)
        if state.done_with_calls or "name" not in action or not isinstance(action.get("arguments"), dict):
            return False
        g = state.sample.gold_output[state.matched]
        if action["name"] != g["name"]:
            return False
        pred = _resolved_args(action["arguments"], state.var_map)
        gold = _resolved_args(g["arguments"], state.gold.variable_maps[state.matched])
        return pred is not None and gold is not None and values_match(pred, gold)

    # ------------------------------------------------------------ transition
    def apply(self, state: NestfulState, action: Any, *, raw_text: str = "") -> Dict[str, Any]:
        """Advance ``state`` with one model action exactly like the interactive protocol
        (execution, feedback, premature-final rule). Returns a step summary."""
        correct = self.is_correct(state, action)
        expected = state.expected_action()
        turn_type = state.turn_type()
        kind = "parse_error"
        reward, done, success = 0.0, False, False
        tool_error = wrong_output = False
        if isinstance(action, dict) and "final_answer" in action:
            kind = "final_answer"
            if not state.results:
                feedback = {"status": "protocol_error",
                            "error": "final_answer before any tool call; issue a tool call first"}
                reward, tool_error = -0.2, True
            else:
                success = answers_match(action["final_answer"], state.sample.gold_answer)
                feedback = {"status": "final", "success": success}
                reward, done = (1.0 if success else 0.0), True
        elif isinstance(action, dict) and {"name", "arguments", "label"} <= set(action):
            kind = "tool_call"
            res, state.var_map, err = execute_one_call(action, state.sample.tools, state.var_map)
            if err:
                feedback, reward, tool_error = {"status": "error", "error": err}, -0.1, True
            else:
                state.results.append(res)
                feedback = {"status": "ok", "label": action["label"], "result": res}
                if correct:
                    state.matched += 1
                else:
                    wrong_output = True
        else:
            kind = "parse_error" if not isinstance(action, dict) or "raw" in action else "other"
            feedback = {"status": "parse_error", "raw": raw_text, "kind": kind}
            reward = -0.1
        valid = kind in ("tool_call", "final_answer")
        state.history.append({"action": action if isinstance(action, dict) else {"raw": raw_text},
                              "feedback": feedback})
        state.prev = PrevTurn(valid=valid, correct=correct, tool_error=tool_error, wrong_output=wrong_output)
        state.turn += 1
        return {"kind": kind, "feedback": feedback, "reward": reward, "done": done, "success": success,
                "valid": valid, "correct": correct, "turn_type": turn_type, "expected": expected}

    # -------------------------------------------------------- reference path
    def reference_path(self, sample: NestfulSample) -> List[ReferenceStep]:
        st = self.initial_state(sample)
        if not st.gold.ok:
            raise ValueError(f"{sample.sample_id}: gold sequence not executable ({st.gold.reason})")
        steps = []
        for k in range(len(sample.gold_output) + 1):
            act = st.expected_action()
            steps.append(ReferenceStep(turn_idx=k, state=copy.deepcopy(st), action=act, turn_type=st.turn_type(),
                                       meta={"matched": st.matched}))
            self.apply(st, act)
        return steps

    # ------------------------------------------------------ perturbed states
    @staticmethod
    def _perturb_value(v: Any, rng: random.Random, refs: Sequence[str]) -> Any:
        if isinstance(v, bool):
            return not v
        if isinstance(v, int):
            return v + rng.choice([1, 2, 3, -1])
        if isinstance(v, float):
            return round(v * rng.choice([1.5, 2.0, 0.5]) + 1.0, 4)
        if isinstance(v, str) and v.startswith("$"):
            others = [r for r in refs if r != v]
            return rng.choice(others) if others else 0
        if isinstance(v, str):
            return v + "x"
        if isinstance(v, list) and v:
            return v[:-1]
        return None

    def wrong_call(self, state: NestfulState, rng: random.Random) -> Optional[Dict[str, Any]]:
        """Gold call ``matched`` with one argument perturbed, s.t. its outcome differs from gold."""
        g = state.sample.gold_output[state.matched]
        names = list(g["arguments"])
        rng.shuffle(names)
        refs = [f"${lbl}.{next(iter(out))}$" for lbl, out in state.var_map.items() if out]
        gold_res = state.gold.results[state.matched]
        for name in names:
            nv = self._perturb_value(g["arguments"][name], rng, refs)
            if nv is None:
                continue
            bad = copy.deepcopy(g)
            bad["arguments"][name] = nv
            if self.is_correct(state, bad):
                continue
            res, _, err = execute_one_call(bad, state.sample.tools, state.var_map)
            if err or not values_match(res, gold_res):
                return bad
        return None

    def perturbed_states(self, sample: NestfulSample, n: int = 1, seed: Optional[int] = None) -> List[PerturbedState]:
        rng = random.Random(seed)
        ref = self.reference_path(sample)
        positions = list(range(len(sample.gold_output)))
        rng.shuffle(positions)
        out: List[PerturbedState] = []
        for k in positions:
            st = copy.deepcopy(ref[k].state)
            bad = self.wrong_call(st, rng)
            if bad is None:
                continue
            summary = self.apply(st, bad)
            out.append(PerturbedState(instance_id=sample.sample_id, turn_idx=k + 1, state=st,
                                      mistake={"call": bad, "feedback": summary["feedback"], "at_turn": k},
                                      history=ref[: k + 1]))
            if len(out) >= n:
                break
        return out
