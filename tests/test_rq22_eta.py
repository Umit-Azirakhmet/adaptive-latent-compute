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


def test_full_step_calibration_overrides_the_smoke(tmp_path):
    import json

    d = tmp_path / ee.STUDY / "rq22_ouro_grpo_sokoban_s0_fullstep"
    assert ee.full_step("sokoban", tmp_path) == {}
    d.mkdir(parents=True)
    (d / "train_log.jsonl").write_text(json.dumps({
        "train/episodes": 128, "grpo/episodes_kept": 96, "train/tokens_prefill_mean": 990, "train/tokens_gen_mean": 10,
        "train/turns_mean": 5, "update_s": 192.0, "rollout_s": 64.0}) + "\n")
    (d / "val_log.jsonl").write_text(json.dumps({"val_time_s": 600.0, "loop/readout_s": 300.0}) + "\n")
    m = ee.full_step("sokoban", tmp_path)
    assert m["s_token"] == pytest.approx(0.002) and m["s_turn_batched"] == pytest.approx(0.1) and m["keep_low"] == 0.75

    class Cfg:
        episodes_per_step, steps, val_every, val_at_start = 128, 100, 25, True
        curriculum = {"phases": [{"until": 1.0, "mix": {"easy": 1.0}}]}

    e = ee.estimate("sokoban", Cfg, {"easy": (5.0, 1000.0)}, {}, {**m, "s_turn_sequential": 1.0, "s_val_turn": 9.0,
                    "s_val_turn_rollout": 9.0}, 20.0, {"easy": 300})
    ph = e["phases"][0]
    assert ph["step_s_low"] == pytest.approx(64 + 192 + 4) and ph["step_s_high"] == pytest.approx(64 + 256 + 4)
    assert e["val_s_each"] == 900.0 and e["n_val"] == 5 and e["calibrated_on_full_step"]
