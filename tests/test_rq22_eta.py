"""RQ2.2 ETA estimator arithmetic (synthetic inputs; no GPU)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq2_2_ouro_grpo_rltt/scripts"))

import estimate_eta as ee  # noqa: E402


def test_step_and_phase_arithmetic():
    s = ee.step_seconds(128, 5.0, 1000.0, 0.25, 0.001, 0.5, 2.0)
    assert s["rollout_s"] == 160.0 and s["update_s"] == 64.0 and s["total_s"] == 226.0
    mixes = ee.phase_mixes("nestful", {"phases": [{"until": 0.3, "mix": {"2": 1.0}}, {"until": 1.0, "mix": "natural"}]},
                           {"2": 0.5, "3": 0.5})
    assert mixes[0] == (0.3, {"2": 1.0}) and mixes[1] == (pytest.approx(0.7), {"2": 0.5, "3": 0.5})


def test_rq1_stats_cover_every_difficulty():
    st = ee.episode_stats(ROOT / "experiments/rq1_depth_sweep/results/episode_summary.csv")
    assert set(st["sokoban"]) == {"easy", "medium", "hard"} and set(st["nestful"]) == {"2", "3", "4+"}
    assert st["sokoban"]["easy"][0] == pytest.approx(5.57)
