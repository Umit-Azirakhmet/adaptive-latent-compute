"""Tool feedback containing non-JSON values (e.g. bytes) must not crash prompt building."""
import json

import numpy as np

from alc.nestful.interactive import _dumps, build_interactive_messages
from alc.splits import nestful_samples


def test_dumps_identical_for_json_values():
    for v in [{"a": 1, "b": [1.5, "x", None]}, 3, "s", [True, {"k": "v"}]]:
        assert _dumps(v) == json.dumps(v)


def test_dumps_handles_bytes_numpy_sets():
    out = json.loads(_dumps({"r": b"abc\xff", "n": np.array([1, 2]), "s": {2, 1}}))
    assert out["r"] == "abc\\xff" and out["n"] == [1, 2] and out["s"] == [1, 2]


def test_build_messages_with_bytes_feedback():
    sample = nestful_samples("val", "2")[0]
    hist = [{"action": {"name": "f", "arguments": {}}, "feedback": {"ok": True, "result": b"\x00bin"}}]
    msgs = build_interactive_messages(sample, hist)
    assert any("bin" in m["content"] for m in msgs)
