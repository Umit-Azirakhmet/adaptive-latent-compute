"""RQ4 report code: plan-following reconstruction, number registry, RQ3 subset loader (CPU, no model)."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq4_multiagent_budget/analysis/rq4_report"))

import rq4data as D  # noqa: E402


def _make_all():
    spec = importlib.util.spec_from_file_location("rq4_make_all", ROOT / "experiments/rq4_multiagent_budget/analysis/rq4_report/make_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plan_following():
    M = _make_all()
    # plan at t0 = [Up, Right]; t0 plays Up (follows), t1 plays Left (off plan -> plan cleared), t2 has no plan;
    # new plan at t3 = [Down]; t3 plays Down (follows)
    row = {"plans": [{"env_turn": 0, "plan": ["Up", "Right"]}, {"env_turn": 3, "plan": ["Down"]}],
           "actions": ["Up</answer>", "Left</answer>", "Up</answer>", "Down</answer>"], "correct": [True, False, True, False]}
    pf = M.plan_following([row])
    assert pf["n"] == 4 and pf["follow"] == 0.5 and pf["off"] == 0.25
    assert pf["follow_ok"] == 0.5 and pf["off_ok"] == 0.0


def test_number_registry():
    M = _make_all()
    M.NUM.clear()
    M.num("abc", 1)
    with pytest.raises(ValueError):
        M.num("abc", 1)
    with pytest.raises(ValueError):
        M.num("ab1", 1)
    assert M.pct(0.123) == "12.3" and M.pct(None) == "--"
    M.NUM.clear()


def test_rq3_subset():
    if not (D.OUT3 / "episodes/test/fixed_d3/sokoban_easy.jsonl").exists():
        pytest.skip("RQ3 episodes not on this machine")
    s = D.rq3_single("fixed_d3")
    assert len(s["rows"]) == 300 and 0 <= s["success"] <= 1
    assert len(D.subset_ids()) == 300
