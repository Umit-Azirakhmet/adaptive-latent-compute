"""RQ4 scripts: condition specs, instance selection, summaries, step sets (CPU, no model)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq4_multiagent_budget/scripts"))
sys.path.insert(0, str(ROOT / "experiments/rq3_depth_controller/scripts"))

import eval_team as ET  # noqa: E402


def test_parse_conditions(tmp_path):
    from alc.controller.policy import DepthPolicyNet, save_controller

    name, cfg, pol, bb = ET.parse_condition("team:P3E1V3")
    assert name == "team_P3E1V3" and cfg == {} and bb == {} and pol().depths == {"planner": 3, "executor": 1, "validator": 3}
    name, cfg, pol, bb = ET.parse_condition("noval:P3E1")
    assert cfg == {"validator": False} and pol().depths == {"planner": 3, "executor": 1}
    name, cfg, pol, bb = ET.parse_condition("single:d2")
    assert cfg["executor_role"] == "single" and pol().choose_roles(["single"]).tolist() == [2]
    p = save_controller(tmp_path / "c.pt", DepthPolicyNet(hidden_size=8), {})
    name, cfg, pol, bb = ET.parse_condition(f"team:ctrl:{p}")
    assert name == "team_ctrl_c" and pol().mode == "argmax"
    name, cfg, pol, bb = ET.parse_condition("team:P3E3V3@P=base,E=rl,V=base")
    assert name == "team_P3E3V3_Pbase_Erl_Vbase" and bb == {"planner": "base", "executor": "rl", "validator": "base", "single": "rl"}
    name, cfg, pol, bb = ET.parse_condition("single:d3@E=base")
    assert name == "single_d3_Ebase" and bb["single"] == "base"
    for bad in ("team:P3E1", "noval:P3E1V2", "x:d2", "single:d5", "team:P3E3V3@P=qwen", "team:P3E3V3@X=base"):
        with pytest.raises(ValueError):
            ET.parse_condition(bad)


def test_instances():
    t = ET.instances("test", "easy", 100)
    assert len(t) == 100 and t[0] == (200000, "easy")
    v = ET.instances("val", "hard", 16)
    assert len(v) == 16 and all(d == "hard" for _, d in v)


def _row(solved, budget=100.0):
    return {"solved": solved, "C_compute": 0.5, "flops_total": 2e12, "moves": 3, "retries": 1, "budget": budget,
            "budget_exhausted_at": 2 if solved else None,
            "role_turns": [{"role": "planner", "depth": 3, "n": 6}, {"role": "executor", "depth": 1, "n": 4},
                           {"role": "validator", "depth": 3, "n": 3}, {"role": "executor", "depth": 1, "n": 4}],
            "validator": [{"attempt": 0, "verdict": "REJECT", "correct": True, "deadlock": False},
                          {"attempt": 1, "verdict": "APPROVE", "correct": False, "deadlock": True}],
            "plans": [{"len": 2, "first_ok": True}]}


def test_summarize_rows():
    s = ET.summarize_rows([_row(True), _row(False)], n_boot=50)
    assert s["success"] == 0.5 and s["depth_planner"] == 3 and s["depth_executor"] == 1
    assert abs(s["share_planner"] - 18 / 35) < 1e-9 and s["ratio_PE"] == 3
    assert s["val_precision"] == 0 and s["val_recall"] == 0 and s["val_deadlock_recall"] == 0
    assert s["val_fp"] == 2 and s["val_fn"] == 2 and s["retry_correct"] == 0
    assert s["exhausted_rate"] == 0.5 and s["plan_first_ok"] == 1.0


def test_rq4_step_sets():
    import run_pipeline as rp

    f = rp.STEP_SETS["rq4_fixed"]()
    assert [s.name for s in f] == ["rq4_budget", "rq4_fixed_conditions"]
    l = rp.STEP_SETS["rq4_learned"]()
    assert (ROOT / l[0].cmds[0][-1]).exists()
