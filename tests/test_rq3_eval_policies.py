"""RQ3 eval_policies.py: policy specs, episode cells/DONE markers, CSV summary."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq3_depth_controller/scripts"))

import eval_policies as ep  # noqa: E402


def test_parse_policies(tmp_path):
    rules = tmp_path / "u.json"
    rules.write_text(json.dumps([{"cutpoints": [0, 1, 2], "name": "u_a"}, {"cutpoints": [1, 1, 3], "name": "u_b"}]))
    p = ep.parse_policies(["fixed:2", "gate:0.3", "oracle", f"uncertainty:{rules}"], level="state")
    assert [n for n, _ in p] == ["fixed_d2", "gate_0.3", "oracle", "u_a", "u_b"]
    for bad in (["fixed:5"], ["gate:1.0"], ["nope"], ["fixed:2", "fixed:2"]):
        with pytest.raises(ValueError):
            ep.parse_policies(bad, level="state")


def test_instances_match_rq1_counts():
    assert len(ep.instances("sokoban", "test", "easy", None)) == 300
    assert len(ep.instances("sokoban", "test", "hard", 5)) == 5
    assert sum(len(ep.instances("nestful", "test", d, None)) for d in ("2", "3", "4+")) == 371


def test_summarize_reads_only_done_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "out_root", lambda: tmp_path)
    monkeypatch.setattr(ep, "RESULTS", tmp_path / "res")
    row = {"solved": True, "C_compute": 0.5, "flops_total": 1.0, "flops_gen": 1.0, "flops_ctrl": 0.0,
           "depths_per_turn": [2], "turn_types": ["planning"], "turns": 1, "valid": [True], "correct": [True]}
    cell = ep.episode_dir("test", None) / "fixed_d2"
    cell.mkdir(parents=True)
    for d in ("easy", "medium", "hard"):
        (cell / f"sokoban_{d}.jsonl").write_text(json.dumps({**row, "difficulty": d}) + "\n")
        if d != "hard":
            (cell / f"sokoban_{d}.DONE").write_text("1\n")
    assert ep.summarize("test", "sokoban") == 0
    txt = (tmp_path / "res/episodes_test_sokoban.csv").read_text().splitlines()
    assert len(txt) == 3 and not any(",all," in l for l in txt)  # hard not done -> no "all" row


def test_controller_spec(tmp_path):
    from alc.controller.policy import DepthPolicyNet, save_controller

    p = save_controller(tmp_path / "sup.pt", DepthPolicyNet(hidden_size=8), {"name": "whatever"})
    out = ep.parse_policies([f"controller:{p}", f"controller:{p}:sample", f"controller:{p}:argmax:0.5"], level="state")
    assert [n for n, _ in out] == ["sup_argmax", "sup_sample", "sup_argmax_b0.5"]
    assert out[2][1]["rule"].depth_penalty == 0.5 and out[1][1]["rule"].mode == "sample"
