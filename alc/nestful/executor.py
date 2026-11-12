"""Execute NESTful tool calls using upstream executable_functions (unmodified).

Tool code runs in sandbox subprocesses (:mod:`alc.nestful.sandbox`) with thread-safe
timeouts; the Task A ``SIGALRM`` timeout only worked in the main thread.
"""

from __future__ import annotations

import functools
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from alc.nestful.paths import NESTFUL_FUNCS, require_nestful
from alc.nestful.sandbox import ToolError, ToolSandbox, default_sandbox


class TimeoutError_(TimeoutError):  # kept for backward compatibility
    pass


@functools.lru_cache(maxsize=8)
def _func_tables(executable_func_dir: str) -> Tuple[frozenset, Dict[str, str]]:
    basic = os.path.join(executable_func_dir, "basic_functions.py")
    with open(os.path.join(executable_func_dir, "func_file_map.json"), "r", encoding="utf-8") as f:
        return frozenset(_get_basic_func_list(basic)), json.load(f)


def _get_basic_func_list(basic_func_file_path: str) -> List[str]:
    func_names = []
    with open(basic_func_file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("def "):
                func_str = line.strip().replace("def ", "")
                func_name = func_str[: func_str.index("(")]
                func_names.append(func_name)
    return func_names


def resolve_arg(value: Any, variable_result_map: Dict[str, Dict[str, Any]]) -> Any:
    if isinstance(value, str) and value.startswith("$") and value.endswith("$"):
        inner = value[1:-1]
        var_l, out_param = inner.split(".", 1)
        return variable_result_map[var_l][out_param]
    if isinstance(value, str) and value.startswith("$var"):
        inner = value[1:]
        var_l, out_param = inner.split(".", 1)
        return variable_result_map[var_l][out_param]
    return value


def execute_one_call(
    call: Dict[str, Any],
    tools: List[Dict[str, Any]],
    variable_result_map: Dict[str, Dict[str, Any]],
    *,
    executable_func_dir: Optional[str] = None,
    timeout_s: int = 10,
    sandbox: Optional[ToolSandbox] = None,
) -> Tuple[Any, Dict[str, Dict[str, Any]], Optional[str]]:
    """Execute a single NESTful-style tool call.

    Returns (result_value, updated_variable_map, error_message_or_None).

    Thread-safe: the tool runs in a sandbox worker subprocess with a hard
    ``timeout_s`` (no ``SIGALRM``), so this can be called from rollout threads.
    """
    require_nestful()
    executable_func_dir = str(executable_func_dir or NESTFUL_FUNCS)
    basic_func_file_name = "basic_functions.py"
    try:
        basic_funcs, func_file_dict = _func_tables(executable_func_dir)
        label = call["label"].replace("$", "")
        spec = [s for s in tools if s["name"] == call["name"]][0]
        output_params = list(spec["output_parameters"].keys())
        arg_val_list = [resolve_arg(v, variable_result_map) for v in call["arguments"].values()]
        file_name = basic_func_file_name if call["name"] in basic_funcs else func_file_dict[call["name"]]
        file_path = os.path.join(executable_func_dir, file_name)
        res = (sandbox or default_sandbox()).call(
            file_path, file_name, call["name"], arg_val_list, timeout_s=timeout_s
        )
        if len(output_params) != 1:
            return None, variable_result_map, "multi-output not supported by upstream executor"
        variable_result_map = dict(variable_result_map)
        variable_result_map[label] = {output_params[0]: res}
        return res, variable_result_map, None
    except ToolError as e:
        return None, variable_result_map, str(e)
    except Exception as e:
        return None, variable_result_map, f"{type(e).__name__}: {e}"


def execute_sequence(
    calls: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    *,
    executable_func_dir: Optional[str] = None,
) -> Tuple[Any, Dict[str, Dict[str, Any]], Optional[str]]:
    variable_result_map: Dict[str, Dict[str, Any]] = {}
    last = None
    for call in calls:
        last, variable_result_map, err = execute_one_call(
            call, tools, variable_result_map, executable_func_dir=executable_func_dir
        )
        if err is not None:
            return None, variable_result_map, err
    return last, variable_result_map, None
