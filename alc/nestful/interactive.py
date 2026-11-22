"""Interactive NESTful adapter: one executable tool call per turn.

This is intentionally separate from the official oneshot NESTful evaluation.
Metrics here are labeled ``metric_family=nestful_interactive`` and must not be
mixed with official scorer numbers.

Root-cause note (Ouro-1.4B): showing full nested ICL sequences taught the model
to skip tools and emit final_answer immediately. This adapter uses format-only
single-object examples and asks for the next tool call only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from alc.nestful.executor import execute_one_call
from alc.nestful.format_utils import parse_interactive_object
from alc.nestful.official_eval import NestfulSample
from alc.interfaces.policy import GenerationConfig, merge_gen_config
from alc.jsonlog.jsonl_logger import JSONLLogger, TurnRecord


INTERACTIVE_SYSTEM = """You are a tool-using assistant for nested API calls.
Each turn, emit EXACTLY ONE compact single-line JSON object and nothing else.
No markdown, no prose, no role tags, no extra lines after the JSON.

Allowed objects:
1) Tool call: {"name":"func","arguments":{...},"label":"$var_k"}
2) Final answer: {"final_answer": <value>}  — ONLY after you have received tool feedback.

Rules:
- Turn 1 MUST be a tool call (never final_answer).
- Do NOT emit a JSON array / list of calls.
- Use only valid JSON literals (numbers, strings, booleans, null, objects, arrays). Never write bare expressions like 2/3.
- Arguments that reuse prior results must use "$var_k.field$" strings.
- Prefer tools from the provided catalog.

Format demos (unrelated to the current query):
Tool call: {"name":"add","arguments":{"arg_0":1,"arg_1":2},"label":"$var_1"}
Next tool call: {"name":"multiply","arguments":{"arg_0":"$var_1.result$","arg_1":3},"label":"$var_2"}
Final (only after feedback): {"final_answer":6}
"""

DEFAULT_INTERACTIVE_GEN = {
    "max_new_tokens": 192,
    "do_sample": False,
    "temperature": 0.0,
    "repetition_penalty": 1.0,
    # Do NOT stop on '}' — it truncates mid-object before label/closing. Instead stop
    # once the first top-level JSON object is complete (brace-aware), or at <|im_end|>.
    "stop_strings": None,
    "stop_on_complete_json_object": True,
    "stop_on_turn_end": True,
}


@dataclass
class InteractiveEpisodeResult:
    sample_id: str
    success: bool
    predicted_answer: Any
    gold_answer: Any
    turns: int
    history: List[Dict[str, Any]] = field(default_factory=list)
    metric_family: str = "nestful_interactive"
    tool_calls: int = 0
    premature_finals: int = 0


def _safe_eq(a: Any, b: Any) -> bool:
    """``a == b`` that never raises (numpy results compare elementwise)."""
    try:
        if hasattr(a, "tolist") and not isinstance(a, (int, float, bool)):
            a = a.tolist()
        if hasattr(b, "tolist") and not isinstance(b, (int, float, bool)):
            b = b.tolist()
        r = a == b
        if getattr(r, "shape", ()) != ():  # elementwise result of two ndarrays
            return bool(getattr(a, "shape", None) == getattr(b, "shape", None) and r.all())
        return bool(r)
    except Exception:
        return False


def answers_match(pred: Any, gold: Any) -> bool:
    # Exact equality first: the decimal-count rounding below misreads floats printed in
    # scientific notation (str(3.6e-06) -> "6e-06" -> 19 "decimals"), which made exactly
    # equal answers fail. Comparisons never raise on numpy outputs (DECISIONS D14).
    if _safe_eq(pred, gold):
        return True
    if type(gold) == float and type(pred) == float:
        dec_no = len(str(gold).split(".")[1]) if "." in str(gold) else 0
        pred = round(pred, dec_no)
    if _safe_eq(pred, gold):
        return True
    if isinstance(pred, tuple) and isinstance(gold, list):
        return _safe_eq(list(pred), gold)
    return False



def _json_default(o: Any) -> Any:
    """Fallback for tool outputs json can't encode (e.g. ``bytes`` from executable functions)."""
    if isinstance(o, (bytes, bytearray)):
        return bytes(o).decode("utf-8", errors="backslashreplace")
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o, key=repr)
    return str(o)


_MAX_INT_DIGITS = 4000  # Python refuses str()/json of ints > 4300 digits (sys.int_info)


def _safe_int(v: int) -> Any:
    """Huge ints (e.g. a sampled factorial(10**5)) become a short placeholder for display."""
    if v.bit_length() > _MAX_INT_DIGITS * 3.32:  # > ~4000 decimal digits
        digits = int(v.bit_length() * 0.30103) + 1
        return f"<int with ~{digits} digits>"
    return v


def _sanitize_keys(obj: Any) -> Any:
    """Make tool feedback printable: stringify non-JSON-safe dict keys (some executable
    tools return tuple keys) and replace ints too large to print (see :func:`_safe_int`)."""
    if isinstance(obj, int) and not isinstance(obj, bool):
        return _safe_int(obj)
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(k, int) and not isinstance(k, bool):
                key = _safe_int(k)
            elif isinstance(k, (str, float, bool)) or k is None:
                key = k
            else:  # unchanged format, e.g. "(1, 2)" for tuple keys; placeholder only if unprintable
                try:
                    key = str(k)
                except ValueError:
                    key = str(_sanitize_keys(list(k)) if isinstance(k, (tuple, frozenset)) else "<unprintable key>")
            out[key] = _sanitize_keys(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_keys(x) for x in obj]
    if isinstance(obj, (set, frozenset)) and any(
            isinstance(x, int) and not isinstance(x, bool) and _safe_int(x) is not x for x in obj):
        return sorted((_sanitize_keys(x) for x in obj), key=repr)
    return obj


def sanitize_feedback(obj: Any) -> Any:
    """Public alias: printable/JSON-safe copy of tool feedback (values untouched otherwise)."""
    return _sanitize_keys(obj)


def _dumps(obj: Any) -> str:
    """``json.dumps`` that never raises on tool feedback; identical output for JSON-native values."""
    return json.dumps(_sanitize_keys(obj), default=_json_default)


def build_interactive_messages(
    sample: NestfulSample,
    history: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    tools_str = json.dumps(sample.tools)
    if not history:
        user = (
            f"Tools (JSON):\n{tools_str}\n\n"
            f"Query:\n{sample.query}\n\n"
            "Emit ONLY your first tool call JSON object now."
        )
    else:
        last = history[-1]
        user = (
            f"Tool feedback: {_dumps(last['feedback'])}\n\n"
            "If more tools are needed, emit the next tool call JSON object. "
            "If the nested computation is complete, emit {\"final_answer\": <value>}."
        )
    messages = [
        {"role": "system", "content": INTERACTIVE_SYSTEM},
        {"role": "user", "content": user},
    ]
    # Include prior assistant actions for multi-turn continuity (compact).
    # Rebuild as alternating history after the initial user message when needed.
    if history:
        # Reconstruct: system + initial query + prior turns.
        first_user = (
            f"Tools (JSON):\n{tools_str}\n\n"
            f"Query:\n{sample.query}\n\n"
            "Emit ONLY your first tool call JSON object now."
        )
        messages = [
            {"role": "system", "content": INTERACTIVE_SYSTEM},
            {"role": "user", "content": first_user},
        ]
        for h in history:
            messages.append({"role": "assistant", "content": _dumps(h["action"])})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Tool feedback: {_dumps(h['feedback'])}\n\n"
                        "If more tools are needed, emit the next tool call JSON object. "
                        "If the nested computation is complete, emit {\"final_answer\": <value>}."
                    ),
                }
            )
    return messages


def run_interactive_episode(
    engine: Any,
    sample: NestfulSample,
    *,
    max_turns: int = 8,
    gen_config: Optional[GenerationConfig] = None,
    logger: Optional[JSONLLogger] = None,
    icl_count: int = 0,  # retained for CLI compat; unused (format demos are fixed)
    constrained_decoding: bool = False,
) -> InteractiveEpisodeResult:
    del icl_count  # format demos replace nested ICL sequences
    # Only fields the caller explicitly set override the defaults.
    base_kwargs = merge_gen_config(DEFAULT_INTERACTIVE_GEN, gen_config).to_dict()
    history: List[Dict[str, Any]] = []
    variable_map: Dict[str, Dict[str, Any]] = {}
    predicted_answer = None
    success = False
    tool_calls = 0
    premature_finals = 0

    for turn in range(max_turns):
        messages = build_interactive_messages(sample, history)
        turn_kwargs = dict(base_kwargs)
        if constrained_decoding:
            from alc.constrained.schemas import interactive_turn_schema

            # Protocol: final_answer only after ≥1 successful tool call.
            turn_kwargs["constrained_decoding"] = True
            turn_kwargs["json_schema"] = interactive_turn_schema(
                sample.tools, allow_final=(tool_calls > 0)
            )
        gen_config = GenerationConfig(
            **{k: v for k, v in turn_kwargs.items() if k in GenerationConfig.__dataclass_fields__}
        )
        result = engine.generate_turn(messages, gen_config=gen_config)
        kind, parsed = parse_interactive_object(result.text)
        action_obj: Dict[str, Any] = parsed if parsed is not None else {"raw": result.text}
        feedback: Dict[str, Any]
        reward = 0.0
        done = False

        if kind == "final_answer":
            used_tools = tool_calls > 0
            if not used_tools:
                premature_finals += 1
                feedback = {
                    "status": "protocol_error",
                    "error": "final_answer before any tool call; issue a tool call first",
                }
                reward = -0.2
            else:
                predicted_answer = action_obj["final_answer"]
                success = answers_match(predicted_answer, sample.gold_answer)
                feedback = {"status": "final", "success": success}
                reward = 1.0 if success else 0.0
                done = True
        elif kind == "tool_call":
            res, variable_map, err = execute_one_call(
                action_obj, sample.tools, variable_map
            )
            if err:
                feedback = {"status": "error", "error": err}
                reward = -0.1
            else:
                tool_calls += 1
                feedback = {
                    "status": "ok",
                    "label": action_obj["label"],
                    "result": res,
                }
        else:
            feedback = {"status": "parse_error", "raw": result.text, "kind": kind}
            reward = -0.1

        history.append(
            {
                "action": action_obj,
                "feedback": feedback,
                "reward": reward,
                "latency_s": result.latency_s,
                "generated_tokens": result.generated_tokens,
                "prompt_tokens": result.prompt_tokens,
                "flops_estimate": (result.compute or {}).get("flops_estimate"),
            }
        )
        if logger is not None:
            logger.log(
                TurnRecord(
                    benchmark="nestful",
                    sample_id=sample.sample_id,
                    turn=turn,
                    observation=sample.query if turn == 0 else feedback,
                    action=action_obj,
                    tool_feedback=feedback,
                    depth=result.depth,
                    generated_tokens=result.generated_tokens,
                    latency_s=result.latency_s,
                    reward=reward,
                    success=success if done else None,
                    compute=result.compute,
                    prompt_tokens=result.prompt_tokens,
                    metric_family="nestful_interactive",
                    episode_done=done,
                    meta={
                        "kind": kind,
                        "constrained_decoding": constrained_decoding,
                    },
                )
            )
        if done:
            break

    return InteractiveEpisodeResult(
        sample_id=sample.sample_id,
        success=success,
        predicted_answer=predicted_answer,
        gold_answer=sample.gold_answer,
        turns=len(history),
        history=history,
        tool_calls=tool_calls,
        premature_finals=premature_finals,
    )
