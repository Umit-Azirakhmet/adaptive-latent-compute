"""Interactive NESTful adapter: one executable tool call per turn.

This is intentionally separate from the official oneshot NESTful evaluation.
Metrics here are labeled ``metric_family=nestful_interactive`` and must not be
mixed with official scorer numbers.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from alc.nestful.executor import execute_one_call
from alc.nestful.official_eval import NestfulSample, _icl_string
from alc.ouro.inference import GenerationConfig, OuroEngine
from alc.jsonlog.jsonl_logger import JSONLLogger, TurnRecord


INTERACTIVE_SYSTEM = """You are a tool-using assistant solving a nested API-call task.
Emit EXACTLY ONE JSON object per turn and nothing else.

Turn protocol:
1. First turn and subsequent tool turns MUST be a single tool call:
   {"name": "func_name", "arguments": {"arg": value}, "label": "$var_k"}
2. After you receive tool feedback, you may issue another tool call, OR
   only when the nested computation is complete emit:
   {"final_answer": <value>}

Hard rules:
- Do NOT emit final_answer on the first turn.
- Do NOT emit a JSON list; one object only.
- Do NOT wrap the JSON in markdown fences.
"""


@dataclass
class InteractiveEpisodeResult:
    sample_id: str
    success: bool
    predicted_answer: Any
    gold_answer: Any
    turns: int
    history: List[Dict[str, Any]] = field(default_factory=list)
    metric_family: str = "nestful_interactive"


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    text = re.sub(r"```json|```", "", text).strip()
    # Prefer first {...} block.
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def answers_match(pred: Any, gold: Any) -> bool:
    if type(gold) == float and type(pred) == float:
        dec_no = len(str(gold).split(".")[1]) if "." in str(gold) else 0
        pred = round(pred, dec_no)
    if pred == gold:
        return True
    if isinstance(pred, tuple) and isinstance(gold, list):
        return list(pred) == gold
    return False


def build_interactive_messages(
    sample: NestfulSample,
    history: List[Dict[str, Any]],
    icl_count: int = 2,
) -> List[Dict[str, str]]:
    tools_str = json.dumps(sample.tools)
    user = (
        f"Available tools:\n{tools_str}\n\n"
        f"Examples of nested tool sequences (for format only):\n{_icl_string(icl_count)}\n\n"
        f"User query:\n{sample.query}\n"
    )
    messages = [
        {"role": "system", "content": INTERACTIVE_SYSTEM},
        {"role": "user", "content": user},
    ]
    for h in history:
        messages.append({"role": "assistant", "content": json.dumps(h["action"])})
        messages.append({"role": "user", "content": f"Tool feedback: {json.dumps(h['feedback'])}"})
    return messages


def run_interactive_episode(
    engine: OuroEngine,
    sample: NestfulSample,
    *,
    max_turns: int = 8,
    gen_config: Optional[GenerationConfig] = None,
    logger: Optional[JSONLLogger] = None,
    icl_count: int = 2,
) -> InteractiveEpisodeResult:
    gen_config = gen_config or GenerationConfig(
        max_new_tokens=256, do_sample=False, temperature=0.0
    )
    history: List[Dict[str, Any]] = []
    variable_map: Dict[str, Dict[str, Any]] = {}
    predicted_answer = None
    success = False

    for turn in range(max_turns):
        messages = build_interactive_messages(sample, history, icl_count=icl_count)
        result = engine.generate_turn(messages, gen_config=gen_config)
        action_obj = _extract_json_object(result.text) or {"raw": result.text}
        feedback: Dict[str, Any]
        reward = 0.0
        done = False

        if "final_answer" in action_obj:
            # Reject premature finals before any successful tool use.
            used_tools = any(
                isinstance(h.get("feedback"), dict) and h["feedback"].get("status") == "ok"
                for h in history
            )
            if not used_tools:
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
        elif "name" in action_obj and "arguments" in action_obj and "label" in action_obj:
            res, variable_map, err = execute_one_call(
                action_obj, sample.tools, variable_map
            )
            if err:
                feedback = {"status": "error", "error": err}
                reward = -0.1
            else:
                feedback = {
                    "status": "ok",
                    "label": action_obj["label"],
                    "result": res,
                }
        else:
            feedback = {"status": "parse_error", "raw": result.text}
            reward = -0.1

        history.append({"action": action_obj, "feedback": feedback, "reward": reward})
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
    )
