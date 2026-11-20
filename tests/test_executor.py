import json
import threading
import time

import pytest

from alc.nestful.executor import execute_one_call
from alc.nestful.official_eval import load_nestful_samples
from alc.nestful.sandbox import ToolSandbox, ToolTimeout


@pytest.fixture()
def fake_funcs(tmp_path):
    (tmp_path / "basic_functions.py").write_text(
        "import time\n"
        "def add(a, b):\n    print('noise on stdout')\n    return a + b\n"
        "def slow(a):\n    time.sleep(a)\n    return a\n"
        "def boom(a):\n    raise ValueError('bad ' + str(a))\n"
    )
    (tmp_path / "func_file_map.json").write_text(json.dumps({}))
    tools = [{"name": n, "output_parameters": {"result": {}}} for n in ("add", "slow", "boom")]
    return str(tmp_path), tools


def _call(name, args, label="$var_1"):
    return {"name": name, "arguments": {f"arg_{i}": a for i, a in enumerate(args)}, "label": label}


def test_basic_and_reference(fake_funcs):
    d, tools = fake_funcs
    res, vm, err = execute_one_call(_call("add", [1, 2]), tools, {}, executable_func_dir=d)
    assert (res, err) == (3, None) and vm == {"var_1": {"result": 3}}
    res2, _, err2 = execute_one_call(_call("add", ["$var_1.result$", 10], "$var_2"), tools, vm, executable_func_dir=d)
    assert (res2, err2) == (13, None)


def test_tool_error_message(fake_funcs):
    d, tools = fake_funcs
    _, _, err = execute_one_call(_call("boom", [1]), tools, {}, executable_func_dir=d)
    assert err == "ValueError: bad 1"


def test_timeout_and_recovery(fake_funcs):
    d, tools = fake_funcs
    t0 = time.monotonic()
    _, _, err = execute_one_call(_call("slow", [30]), tools, {}, executable_func_dir=d, timeout_s=1)
    assert "Time limit exceeded" in err and time.monotonic() - t0 < 10
    res, _, err = execute_one_call(_call("add", [2, 2]), tools, {}, executable_func_dir=d)
    assert (res, err) == (4, None)


def test_works_in_worker_threads(fake_funcs):
    d, tools = fake_funcs
    out = {}

    def run(i):
        out[i] = execute_one_call(_call("add", [i, i]), tools, {}, executable_func_dir=d)

    ths = [threading.Thread(target=run, args=(i,)) for i in range(8)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert all(out[i][0] == 2 * i and out[i][2] is None for i in range(8))


def test_parallel_timeouts_are_independent(fake_funcs):
    d, tools = fake_funcs
    sb = ToolSandbox()
    path = d + "/basic_functions.py"
    errs = {}

    def slow():
        try:
            sb.call(path, "basic_functions.py", "slow", [30], timeout_s=1)
        except ToolTimeout as e:
            errs["slow"] = e

    t = threading.Thread(target=slow)
    t.start()
    assert sb.call(path, "basic_functions.py", "add", [1, 1], timeout_s=5) == 2
    t.join()
    assert "slow" in errs
    sb.close()


def test_real_nestful_call_in_thread():
    s = [x for x in load_nestful_samples(limit=50) if x.gold_output][0]
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", execute_one_call(s.gold_output[0], s.tools, {})))
    t.start(); t.join()
    assert out["r"][2] is None, out["r"]


def test_module_level_rng_is_reseeded_each_call(tmp_path):
    (tmp_path / "basic_functions.py").write_text(
        "import random\nrandom.seed(7)\ndef draw(n):\n    return [random.randint(0, 999) for _ in range(n)]\n")
    (tmp_path / "func_file_map.json").write_text("{}")
    tools = [{"name": "draw", "output_parameters": {"out": {}}}]
    c = {"name": "draw", "arguments": {"n": 5}, "label": "$var_1"}
    a = execute_one_call(c, tools, {}, executable_func_dir=str(tmp_path))[0]
    b = execute_one_call(c, tools, {}, executable_func_dir=str(tmp_path))[0]
    assert a == b
