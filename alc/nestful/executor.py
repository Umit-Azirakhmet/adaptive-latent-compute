"""Execute NESTful tool calls using upstream executable_functions (unmodified)."""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import sys
from typing import Any, Dict, List, Optional, Tuple

from alc.nestful.paths import NESTFUL_FUNCS, require_nestful


class TimeoutError_(TimeoutError):
    pass


def _handler(signum, frame):
    raise TimeoutError_("Time limit exceeded!")


def _get_basic_func_list(basic_func_file_path: str) -> List[str]:
    func_names = []
    with open(basic_func_file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("def "):
                func_str = line.strip().replace("def ", "")
                func_name = func_str[: func_str.index("(")]
                func_names.append(func_name)
    return func_names


def _load_module(file_path: str, file_name: str):
    spec = importlib.util.spec_from_file_location(file_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[file_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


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
) -> Tuple[Any, Dict[str, Dict[str, Any]], Optional[str]]:
    """Execute a single NESTful-style tool call.

    Returns (result_value, updated_variable_map, error_message_or_None).
    """
    require_nestful()
    executable_func_dir = executable_func_dir or str(NESTFUL_FUNCS)
    basic_func_file_name = "basic_functions.py"
    basic_func_file_path = os.path.join(executable_func_dir, basic_func_file_name)
    basic_func_list = _get_basic_func_list(basic_func_file_path)
    with open(os.path.join(executable_func_dir, "func_file_map.json"), "r", encoding="utf-8") as f:
        func_file_dict = json.load(f)

    try:
        signal.signal(signal.SIGALRM, _handler)
        signal.alarm(timeout_s)

        label = call["label"].replace("$", "")
        spec = [s for s in tools if s["name"] == call["name"]][0]
        output_params = list(spec["output_parameters"].keys())
        arg_val_list = [resolve_arg(v, variable_result_map) for v in call["arguments"].values()]

        if call["name"] in basic_func_list:
            file_name = basic_func_file_name
        else:
            file_name = func_file_dict[call["name"]]
        file_path = os.path.join(executable_func_dir, file_name)
        mod = _load_module(file_path, file_name)
        func = getattr(mod, call["name"])
        res = func(*arg_val_list)

        if len(output_params) != 1:
            signal.alarm(0)
            return None, variable_result_map, "multi-output not supported by upstream executor"

        variable_result_map = dict(variable_result_map)
        variable_result_map[label] = {output_params[0]: res}
        signal.alarm(0)
        return res, variable_result_map, None
    except Exception as e:
        try:
            signal.alarm(0)
        except Exception:
            pass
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
