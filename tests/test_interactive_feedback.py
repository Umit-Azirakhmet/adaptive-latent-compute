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


def test_huge_int_feedback_is_printable():
    import json

    from alc.nestful.interactive import _dumps, sanitize_feedback

    big = 10 ** 6000
    fb = {"status": "ok", "label": "$var1", "result": {"output_0": big, big: [big, 3]}}
    out = sanitize_feedback(fb)
    assert str(out) and json.loads(_dumps(fb))["result"]["output_0"].startswith("<int with ~6001 digits")
    assert sanitize_feedback({"x": 12345}) == {"x": 12345}  # normal ints untouched


def test_sanitize_keeps_tuple_key_format_and_handles_sets():
    from alc.nestful.interactive import _dumps, sanitize_feedback

    assert sanitize_feedback({(1, 2): 3}) == {"(1, 2)": 3}
    assert str(sanitize_feedback({"r": {10 ** 6000, 1}}))  # huge int inside a set
    assert sanitize_feedback({"r": {1, 2}}) == {"r": {1, 2}}  # normal sets untouched
    assert _dumps({(1, 2): 3}) == '{"(1, 2)": 3}'
