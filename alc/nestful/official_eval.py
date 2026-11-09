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
from alc.ouro.inference import GenerationConfig, OuroEngine
from alc.jsonlog.jsonl_logger import JSONLLogger, TurnRecord


OFFICIAL_PARSER_MODEL_NAME = "Hammer2.0-7b"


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


def build_official_prompt(sample: NestfulSample, icl_count: int = 3) -> str:
    """Build prompt using upstream Hammer2.0-7b template from PROMPTS.json.

    Upstream ``instruct_data_prep.get_instruct_data`` falls back to ``.replace``
    when ``.format`` fails because JSON examples in the template contain braces.
    """
    with open(NESTFUL_PROMPTS, "r", encoding="utf-8") as f:
        prompts = json.load(f)
    template = prompts["Hammer2.0-7b"]
    icl = _icl_string(icl_count)
    tools = json.dumps(sample.tools)
    try:
        return template.format(
            FUNCTION_STR=tools,
            ICL_EXAMPLES=icl,
            QUERY=sample.query,
        )
    except (KeyError, ValueError):
        return (
            template.replace("{FUNCTION_STR}", tools)
            .replace("{ICL_EXAMPLES}", icl)
            .replace("{QUERY}", sample.query)
        )


def score_with_official_scorer(
    predictions: List[Dict[str, Any]],
    *,
    model_name: str = OFFICIAL_PARSER_MODEL_NAME,
    executable_func_dir: Optional[str] = None,
) -> Dict[str, Any]:
    _ensure_nestful_on_path()
    from scorer import calculate_scores, print_result  # type: ignore

    executable_func_dir = executable_func_dir or str(NESTFUL_FUNCS)
    result = calculate_scores(predictions, model_name, executable_func_dir)
    print_result(result, model_name)
    return result


def run_official_inference(
    engine: OuroEngine,
    samples: Iterable[NestfulSample],
    *,
    icl_count: int = 3,
    gen_config: Optional[GenerationConfig] = None,
    logger: Optional[JSONLLogger] = None,
) -> List[Dict[str, Any]]:
    gen_config = gen_config or GenerationConfig(
        max_new_tokens=512, do_sample=False, temperature=0.0
    )
    outputs: List[Dict[str, Any]] = []
    for sample in samples:
        prompt = build_official_prompt(sample, icl_count=icl_count)
        result = engine.generate(prompt, gen_config=gen_config)
        # Match upstream eval.py serialization for scorer compatibility.
        row = {
            "sample_id": sample.sample_id,
            "input": prompt,
            "output": json.dumps(sample.gold_output),
            "gold_answer": json.dumps(sample.gold_answer),
            "tools": json.dumps(sample.tools),
            "generated_text": result.text,
            "actual_model": engine.model_id,
            "parser_model_name": OFFICIAL_PARSER_MODEL_NAME,
            "depth": result.depth,
            "latency_s": result.latency_s,
            "generated_tokens": result.generated_tokens,
            "compute": result.compute,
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
                    meta={"mode": "official_oneshot", "parser_model_name": OFFICIAL_PARSER_MODEL_NAME},
                )
            )
    return outputs


def write_predictions_jsonl(path: str, rows: List[Dict[str, Any]]) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
