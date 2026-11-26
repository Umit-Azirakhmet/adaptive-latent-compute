"""RQ3 harness: state-level scoring against labels, summaries, curve utilities."""
import json

import numpy as np
import pytest

from alc.controller import harness as H
from alc.controller.baselines import (FixedDepth, LabelOracle, UncertaintyRule, fit_cutpoints, load_labels,
                                      mix_for_mean_depth)
from alc.controller.features import Loop1Features


def _toy(tmp_path):
    labels, turns = {}, {f"ouro_d{d}": {} for d in (1, 2, 3, 4)}
    turns["ouro_gate_0.3"] = {}
    corr = {"a": [False, True, True, True], "b": [True, True, True, True], "c": [False] * 4, "d": [False, False, True, False]}
    for i, (h, c) in enumerate(corr.items()):
        od = next((k + 1 for k, ok in enumerate(c) if ok), "none")
        labels[h] = {"env": "sokoban", "instance_id": f"i{i // 2}", "turn_idx": i, "turn_type": H.TURN_TYPES[i],
                     "difficulty": "easy", "state_hash": h, "correct_at_depth": c, "oracle_depth": od}
        for d in (1, 2, 3, 4):
            turns[f"ouro_d{d}"][h] = {"correct": c[d - 1], "gen_tokens": 4, "prefill_tokens": 100,
                                      "FLOPs": float(d * 100), "valid_format": True}
        turns["ouro_gate_0.3"][h] = {"correct": c[3], "gen_tokens": 4, "prefill_tokens": 100, "FLOPs": 400.0,
                                     "valid_format": True, "depth_per_turn": 2.5}
    p = tmp_path / "l.jsonl"
    p.write_text("".join(json.dumps(v) + "\n" for v in labels.values()))
    return load_labels(p), turns


def test_fixed_oracle_gate_rows_and_summary(tmp_path):
    labels, turns = _toy(tmp_path)
    hs = list(labels)
    assert H.check_labels_vs_turns(labels, turns) == {"states": 4, "missing_rows": 0, "disagreements": 0}
    s4 = H.summarize_states(H.eval_rule_states(FixedDepth(4), hs, labels, turns), n_boot=50)
    assert s4["accuracy"] == 0.5 and s4["C_compute"] == 1.0 and s4["flops_per_state"] == 400
    assert s4["over_thinking"] == 1.0 and s4["under_thinking"] == 0
    so = H.summarize_states(H.eval_rule_states(LabelOracle(labels), hs, labels, turns), n_boot=0)
    assert so["accuracy"] == 0.75 and so["exact_oracle"] == 1.0 and so["mean_depth_none_states"] == 4
    assert so["C_compute"] == pytest.approx((2 + 1 + 4 + 3) / 16)
    sg = H.summarize_states(H.eval_gate_states(0.3, hs, labels, turns), n_boot=0)
    assert sg["C_compute"] == pytest.approx(2.5 / 4) and sg["accuracy"] == 0.5
    assert s4["accuracy_lo"] <= s4["accuracy"] <= s4["accuracy_hi"]


def test_uncertainty_rule_uses_cache_and_charges_loop1(tmp_path):
    labels, turns = _toy(tmp_path)
    hs = list(labels)
    ent = np.array([0.1, 0.5, 0.9, 2.0], np.float32)
    cache = {"index": {h: i for i, h in enumerate(hs)},
             "features": Loop1Features(np.zeros((4, 2), np.float32), ent, 1 - ent / 3, np.full(4, 50), np.full(4, 5))}
    rule = UncertaintyRule([0.2, 0.6, 1.0])
    rows = H.eval_rule_states(rule, hs, labels, turns, cache)
    assert [r["depth"] for r in rows] == [1, 2, 3, 4]
    assert all(r["flops_ctrl"] > 0 for r in rows)
    with pytest.raises(ValueError):
        H.eval_rule_states(rule, hs, labels, turns, None)


def test_fit_cutpoints_hits_mix():
    s = np.random.default_rng(0).random(10000)
    cut = fit_cutpoints(s, [0.1, 0.2, 0.3, 0.4])
    d = UncertaintyRule(cut).choose(H.TurnBatch(Loop1Features(np.zeros((len(s), 1)), s, s, s, s),
                                                np.zeros(len(s)), np.ones(len(s)), np.zeros(len(s)))).depths
    np.testing.assert_allclose(np.bincount(d, minlength=5)[1:] / len(s), [0.1, 0.2, 0.3, 0.4], atol=0.01)
    assert mix_for_mean_depth(2.5) == [0, 0.5, 0.5, 0] and mix_for_mean_depth(4.0) == [0, 0, 0, 1.0]
    with pytest.raises(ValueError):
        UncertaintyRule([1, 0, 2])


def test_curves():
    pts = [(0.25, 0.0), (0.5, 0.2), (0.75, 0.6), (1.0, 0.62), (0.9, 0.5)]  # (0.9, 0.5) is dominated
    assert H.success_at(pts, 0.625) == pytest.approx(0.4)
    assert H.success_at(pts, 0.1) is None and H.success_at(pts, 1.2) == pytest.approx(0.62)
    assert H.compute_at(pts, 0.6) == pytest.approx(0.75) and H.compute_at(pts, 0.4) == pytest.approx(0.625)
    assert H.compute_at(pts, 0.7) is None
    assert 0 < H.pareto_area(pts) < 0.62


def test_summarize_episodes():
    rows = [{"solved": True, "C_compute": 0.5, "flops_total": 2.0, "flops_gen": 1.5, "flops_ctrl": 0.5,
             "depths_per_turn": [1, 3], "turn_types": ["planning", "routine"], "turns": 2, "valid": [True, True],
             "correct": [True, False]},
            {"solved": False, "C_compute": 1.0, "flops_total": 4.0, "flops_gen": 4.0, "flops_ctrl": 0.0,
             "depths_per_turn": [4], "turn_types": ["planning"], "turns": 1, "valid": [False], "correct": [False]}]
    s = H.summarize_episodes(rows, n_boot=100)
    assert s["success"] == 0.5 and s["C_compute"] == 0.75 and s["depth_planning"] == 2.5 and s["depth_t1"] == 3
    assert s["valid_rate"] == pytest.approx(2 / 3) and s["per_turn_accuracy"] == pytest.approx(1 / 3)
