import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

P = Path(__file__).resolve().parents[1] / "experiments/rq2_2_ouro_grpo_rltt/scripts/val_trajectories.py"
spec = importlib.util.spec_from_file_location("val_trajectories", P)
vt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vt)


def test_record_keeps_actions_and_distances():
    turns = [NS(action_text="Up</answer>", info={"correct": True, "action_is_effective": True, "valid": True, "turn_type": "planning",
                                                 "dist_before": 2, "dist_after": 1}),
             NS(action_text="Left</answer>", info={"correct": False, "action_is_effective": False, "valid": True,
                                                   "turn_type": "routine", "dist_before": 1, "dist_after": None})]
    r = vt.record(NS(turns=turns, instance_id="sokoban-easy-1", success=False, reward=-0.02,
                     meta={"seed": 1, "difficulty": "easy", "max_turns": 10, "optimal_len": 2}))
    assert r["dist"] == [2, 1, None] and r["effective"] == [True, False] and r["actions"][0] == "Up</answer>"
    json.dumps(r)


@pytest.mark.parametrize("n,match", [(2, True), (1, False)])
def test_compare_with_logged(n, match):
    recs = [{"success": i < n} for i in range(4)]
    assert vt.compare(recs, {"success_rate": 0.5, "episodes": 4.0})["match"] is match


def test_run_dirs_and_models():
    assert vt.run_dir("rq21_x", Path("o")) == Path("o/rq2_1_qwen_grpo/rq21_x")
    assert vt.run_dir("rq22_x", Path("o")) == Path("o/rq2_2_ouro_grpo_rltt/rq22_x")
    for run, adapter, row in vt.MODELS.values():
        assert (adapter is None) == (row == 0)
