"""RQ3 item 0: state-hash match between Eval B states and oracle labels, manifest contents."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq3_depth_controller/scripts"))

import check_label_states as cls  # noqa: E402


def _w(p, hashes):
    p.write_text("".join(json.dumps({"state_hash": h, "x": i}) + "\n" for i, h in enumerate(hashes)))
    return p


def test_exact_match_with_duplicate_state_lines(tmp_path):
    s = _w(tmp_path / "s.jsonl", ["a", "b", "b", "c"])  # duplicates merged, like 10,248 vs 10,225
    l = _w(tmp_path / "l.jsonl", ["a", "b", "c"])
    out = tmp_path / "m.json"
    assert cls.main(["--states", str(s), "--labels", str(l), "--out", str(out)]) == 0
    m = json.loads(out.read_text())
    assert m["match"] and m["files"]["states"]["lines"] == 4 and m["files"]["states"]["unique_state_hash"] == 3
    assert m["files"]["states"]["duplicate_lines"] == 1
    assert m["files"]["labels"]["sha256"] == cls.sha256(l) and len(m["files"]["labels"]["sha256"]) == 64


def test_missing_and_extra_fail(tmp_path):
    s = _w(tmp_path / "s.jsonl", ["a", "x"])
    l = _w(tmp_path / "l.jsonl", ["a", "b"])
    out = tmp_path / "m.json"
    assert cls.main(["--states", str(s), "--labels", str(l), "--out", str(out)]) == cls.EXIT_MISMATCH
    m = json.loads(out.read_text())
    assert m["labels_missing_from_states"] == 1 and m["states_not_in_labels"] == 1 and not m["match"]


def test_missing_file_fails(tmp_path):
    l = _w(tmp_path / "l.jsonl", ["a"])
    out = tmp_path / "m.json"
    assert cls.main(["--states", str(tmp_path / "nope"), "--labels", str(l), "--out", str(out)]) == cls.EXIT_MISMATCH
    assert json.loads(out.read_text())["files"]["states"]["exists"] is False
