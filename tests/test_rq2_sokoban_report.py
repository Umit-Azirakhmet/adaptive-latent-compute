import importlib.util
import math
from pathlib import Path

import pytest

P = Path(__file__).resolve().parents[1] / "experiments/rq2_2_ouro_grpo_rltt/analysis/sokoban_report"


def load(name):
    spec = importlib.util.spec_from_file_location(name, P / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


d = load("data")


def test_paired_counts_and_exact_p():
    r = d.paired([True, True, False, False, False], [True, False, True, True, True])
    assert (r["won"], r["lost"]) == (3, 1) and r["diff"] == pytest.approx(0.4)
    assert r["p"] == pytest.approx(2 * (1 + 4) / 16)
    assert d.paired([True], [True])["p"] == 1.0
    with pytest.raises(ValueError):
        d.paired([True], [])


def test_wilson_contains_p_and_rolling():
    lo, hi = d.wilson(115, 300)
    assert lo < 115 / 300 < hi and hi - lo == pytest.approx(0.11, abs=0.01)
    assert d.rolling([1, 2, 3], 2) == [1, 1.5, 2.5]
    mu, h = d.cluster_mean([0.0, 1.0])
    assert mu == 0.5 and h == pytest.approx(d.Z * math.sqrt(0.5) / math.sqrt(2))


def test_echo_and_failure_kinds():
    assert d.is_echo(["Up", "Up ", "Up", "Up"]) and not d.is_echo(["Up", "Up", "Up", "Down"])
    base = {"success": False, "actions": ["Up", "Down"], "dist": [3, 3, 3]}
    assert d.failure_kind({**base, "success": True}, [1]) is None
    assert d.failure_kind({**base, "dist": [3, None]}, [1, 2]) == "deadlock"
    assert d.failure_kind({**base, "actions": ["Up"] * 4}, [1, 2]) == "repeat"
    assert d.failure_kind(base, [1, 2, 1, 2]) == "cycle"
    assert d.failure_kind(base, [1, 2, 3]) == "out_of_moves"


def test_replay_is_deterministic_and_logs_distance():
    r1 = d.replay(100000, "easy", ["Up</answer>", "Left</answer>"])
    r2 = d.replay(100000, "easy", ["Up</answer>", "Left</answer>"])
    assert r1["states"] == r2["states"] and len(r1["states"]) == len(r1["infos"]) + 1


def test_collapse_and_pick_frames():
    import sys

    sys.path.insert(0, str(P))
    b = load("boards")
    mk = lambda a, eff, d0=3, d1=3: {"valid": True, "action": a, "action_is_effective": eff, "correct": False, "dist_before": d0, "dist_after": d1}
    infos = [mk("Up", True), mk("Up", False), mk("Up", False), mk("Left", False)]
    g = b.collapse(infos)
    assert g == [(0, 1), (1, 2), (3, 1)]
    infos = [mk("Up", True)] * 5 + [mk("Down", True, 3, None)]
    g = b.collapse(infos)
    kinds = [b.move_kind(i) for i in infos]
    assert kinds[-1] == "dead" and b.pick_frames(g, kinds, 4) == [0, 1, 2, 5] and b.pick_frames(g, kinds, 10) == list(range(6))


def test_board_svg_is_valid_xml():
    import sys
    import xml.etree.ElementTree as ET

    sys.path.insert(0, str(P))
    b = load("boards")
    r = d.replay(100000, "easy", ["Up</answer>"])
    ET.fromstring(b.svg(100, 100, b.board(r["fixed"], r["states"][0], r["targets"], 0, 0, 10)))


def test_stuck_breakdown_splits_by_ending():
    def rec(actions, success, dist):
        return {"actions": actions, "success": success, "dist": dist}
    recs = [rec(["Up"] * 4, False, [3, 2, None, None, None]),        # stuck, fatal move = turn 2
            rec(["Up"] * 4, False, [3, 3, 3, 3, 3]),                  # stuck, still solvable
            rec(["Up"] * 4, True, [4, 3, 2, 1, 0]),                   # four equal moves, solved
            rec(["Up", "Left"], False, [2, None, None])]              # deadlock, not stuck
    out = d.stuck_breakdown(recs)
    assert (out["stuck"], out["deadlocked"], out["open"], out["solved"], out["n_dead"]) == (3, 1, 1, 1, 2)
    assert out["first_dead_median"] == 1.5


def test_flips_counts_by_ending():
    won, lost = d.flips(["deadlock", "repeat", "solved", "solved", "cycle"], ["solved", "solved", "deadlock", "solved", "cycle"])
    assert won == {"deadlock": 1, "repeat": 1} and lost == {"deadlock": 1}
