"""Official NESTful evaluation path (prompting + upstream scorer).

Does not modify vendor code. Uses ``third_party/NESTFUL/src`` via sys.path and
invokes upstream ``calculate_scores``.

Ouro is not in the official model-name table. We reuse the ``Hammer2.0-7b``
prompt/parser pair (JSON list of tool calls) for format compatibility, and log
``actual_model=Ouro-1.4B`` separately. Official metrics are labeled
``metric_family=nestful_official``.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from alc.nestful.paths import (
    NESTFUL_DATA,
    NESTFUL_FUNCS,
    NESTFUL_ICL,
    NESTFUL_PROMPTS,
    NESTFUL_SRC,
    require_nestful,
)
from alc.interfaces.policy import Context, GenerationConfig, merge_gen_config
from alc.nestful.stopping import truncate_to_first_top_level
from alc.jsonlog.jsonl_logger import JSONLLogger, TurnRecord


OFFICIAL_PARSER_MODEL_NAME = "Hammer2.0-7b"

# Appended inside the upstream Hammer template (before [END OF QUERY]).
# Keeps the Hammer JSON-list schema for the official scorer; only adds
# anti-loop / stop guidance needed for Ouro-1.4B base models.
OURO_OFFICIAL_ADDENDUM = """
[BEGIN OF EXTRA CONSTRAINTS]
Your entire answer must be ONE JSON array of tool calls. The first character must be '['.
Never write explanations, analysis, or 'Okay, let's see' prose.
Do not emit an empty list []. Emit the minimum non-empty tool sequence (typically 2-6 calls).
Do not repeat tool calls. Stop immediately after the closing ']'.
Argument values must be JSON literals only (numbers, strings, booleans, null, objects, arrays).
Never write expressions like 2/3, 23*5, or 5/6 inside JSON — pass the operands via tool calls instead.
[END OF EXTRA CONSTRAINTS]
"""

# Prefill the assistant turn with '[' so decoding continues inside a JSON array.
# The prefill is prepended to generated_text for the official scorer.
OURO_ASSISTANT_PREFILL = "["

# Empirically selected for Ouro-1.4B (d=2, n=10 ablations):
# - anti_loop prompt helps most
# - stop_strings=[']'] is UNSAFE (fires inside nested list args)
# - stop_on_complete_json_array stops only when the top-level array closes
# - avoid strong repetition_penalty (breaks JSON into prose on some samples)
DEFAULT_OFFICIAL_GEN = {
    "max_new_tokens": 320,
    "do_sample": False,
    "temperature": 0.0,
    "repetition_penalty": 1.0,
    "stop_strings": None,
    "stop_on_complete_json_array": True,
}


@dataclass
class NestfulSample:
    sample_id: str
    query: str
    tools: List[Dict[str, Any]]
    gold_output: List[Dict[str, Any]]
    gold_answer: Any
    raw: Dict[str, Any]


def _ensure_nestful_on_path() -> None:
    require_nestful()
    src = str(NESTFUL_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)


def load_nestful_samples(path: Optional[str] = None, limit: Optional[int] = None) -> List[NestfulSample]:
    require_nestful()
    data_path = Path(path) if path else NESTFUL_DATA
    samples: List[NestfulSample] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            tools = obj["tools"]
            output = obj["output"]
            if isinstance(tools, str):
                tools = json.loads(tools)
            if isinstance(output, str):
                output = json.loads(output)
            samples.append(
                NestfulSample(
                    sample_id=obj["sample_id"],
                    query=obj["input"],
                    tools=tools,
                    gold_output=output,
                    gold_answer=obj["gold_answer"],
                    raw=obj,
                )
            )
            if limit is not None and len(samples) >= limit:
                break
    return samples


def _icl_string(icl_count: int = 3) -> str:
    with open(NESTFUL_ICL, "r", encoding="utf-8") as f:
        examples = json.load(f)[:icl_count]
    parts = []
    for idx, ex in enumerate(examples, start=1):
        parts.append(
            f"\n#Example-{idx}\nInput: {ex['input']}\nOutput: {json.dumps(ex['output'])}\n"
        )
    return "".join(parts)


def build_official_prompt(
    sample: NestfulSample,
    icl_count: int = 3,
    *,
    anti_loop: bool = True,
) -> str:
    """Build prompt using upstream Hammer2.0-7b template from PROMPTS.json.

    Upstream ``instruct_data_prep.get_instruct_data`` falls back to ``.replace``
    when ``.format`` fails because JSON examples in the template contain braces.

    When ``anti_loop`` is True (default), insert Ouro-specific stop constraints
    before ``[END OF QUERY]`` without changing the Hammer output schema.
    """
    with open(NESTFUL_PROMPTS, "r", encoding="utf-8") as f:
        prompts = json.load(f)
    template = prompts["Hammer2.0-7b"]
    icl = _icl_string(icl_count)
    tools = json.dumps(sample.tools)
    try:
        prompt = template.format(
            FUNCTION_STR=tools,
            ICL_EXAMPLES=icl,
            QUERY=sample.query,
        )
    except (KeyError, ValueError):
        prompt = (
            template.replace("{FUNCTION_STR}", tools)
            .replace("{ICL_EXAMPLES}", icl)
            .replace("{QUERY}", sample.query)
        )
    if anti_loop:
        prompt = prompt.replace(
            "[END OF QUERY]",
            OURO_OFFICIAL_ADDENDUM + "\n[END OF QUERY]",
        )
    return prompt


def score_with_official_scorer(
    predictions: List[Dict[str, Any]],
    *,
    model_name: str = OFFICIAL_PARSER_MODEL_NAME,
    executable_func_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run upstream scorer; clear SIGALRM handler afterward (vendor leak)."""
    import signal

    _ensure_nestful_on_path()
    # Never write .pyc into the vendor checkout (it tracks a __pycache__ file).
    # (the scorer also imports the tool files while computing the win rate).
    _dwb, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    from scorer import calculate_scores, print_result  # type: ignore

    executable_func_dir = executable_func_dir or str(NESTFUL_FUNCS)
    try:
        result = calculate_scores(predictions, model_name, executable_func_dir)
        print_result(result, model_name)
        return result
    finally:
        sys.dont_write_bytecode = _dwb
        # Upstream scorer installs SIGALRM and can leave it armed on some paths.
        try:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
        except Exception:
            pass


def run_official_inference(
    engine: Any,
    samples: Iterable[NestfulSample],
    *,
    icl_count: int = 3,
    gen_config: Optional[GenerationConfig] = None,
    logger: Optional[JSONLLogger] = None,
    constrained_decoding: bool = False,
) -> List[Dict[str, Any]]:
    """Run official oneshot inference.

    When ``constrained_decoding`` is True, token masks force a valid JSON array
    of tool-call objects (syntax only). Assistant ``[`` prefill is skipped so the
    schema owns the opening bracket; the official Hammer scorer is unchanged.
    """
    # Only fields the caller explicitly set override the validated defaults.
    base = merge_gen_config(DEFAULT_OFFICIAL_GEN, gen_config).to_dict()
    if constrained_decoding:
        from alc.constrained.schemas import official_tool_call_array_schema

        base["constrained_decoding"] = True
        base["json_schema"] = official_tool_call_array_schema()
        # Schema completion handles termination; brace-stop is redundant.
        base["stop_on_complete_json_array"] = False
    gen_config = GenerationConfig(**{k: v for k, v in base.items() if k in GenerationConfig.__dataclass_fields__})

    outputs: List[Dict[str, Any]] = []
    for sample in samples:
        prompt = build_official_prompt(sample, icl_count=icl_count, anti_loop=True)
        if constrained_decoding:
            # No '[' prefill: constrained decoding must emit the full array.
            prompt_pref = prompt
            result = engine.generate(prompt_pref, gen_config=gen_config)
            generated_text = result.text
            prefill_used = ""
        else:
            # Force JSON-array mode via assistant prefill (not post-hoc repair). The
            # prefill is passed as Context.prefill so the array stopper sees the '['.
            prompt_pref = prompt + OURO_ASSISTANT_PREFILL
            result = engine.generate(Context(text=prompt, prefill=OURO_ASSISTANT_PREFILL), gen_config=gen_config)
            generated_text = OURO_ASSISTANT_PREFILL + result.text
            prefill_used = OURO_ASSISTANT_PREFILL
        raw_generated_text = generated_text
        if gen_config.stop_on_complete_json_array or constrained_decoding:
            # The stopper checks every few tokens, so it can overshoot the closing ']' by
            # a few tokens; cut exactly where a perfect stop would have (first top-level array).
            generated_text = truncate_to_first_top_level(generated_text, "[")
        # Match upstream eval.py serialization for scorer compatibility.
        row = {
            "sample_id": sample.sample_id,
            "input": prompt_pref,
            "output": json.dumps(sample.gold_output),
            "gold_answer": json.dumps(sample.gold_answer),
            "tools": json.dumps(sample.tools),
            "generated_text": generated_text,
            "generated_text_raw": raw_generated_text,
            "actual_model": getattr(engine, "name", engine.model_id),
            "model_path": engine.model_id,
            "parser_model_name": OFFICIAL_PARSER_MODEL_NAME,
            "depth": result.depth,
            "latency_s": result.latency_s,
            "generated_tokens": result.generated_tokens,
            "prompt_tokens": result.prompt_tokens,
            "compute": result.compute,
            "assistant_prefill": prefill_used,
            "constrained_decoding": constrained_decoding,
        }
        outputs.append(row)
        if logger is not None:
            logger.log(
                TurnRecord(
                    benchmark="nestful",
                    sample_id=sample.sample_id,
                    turn=0,
                    observation=sample.query,
                    action=result.text,
                    tool_feedback=None,
                    depth=result.depth,
                    generated_tokens=result.generated_tokens,
                    latency_s=result.latency_s,
                    reward=None,
                    success=None,
                    compute=result.compute,
                    prompt_tokens=result.prompt_tokens,
                    metric_family="nestful_official",
                    meta={
                        "mode": "official_oneshot",
                        "parser_model_name": OFFICIAL_PARSER_MODEL_NAME,
                        "constrained_decoding": constrained_decoding,
                    },
                )
            )
    return outputs


def write_predictions_jsonl(path: str, rows: List[Dict[str, Any]]) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
