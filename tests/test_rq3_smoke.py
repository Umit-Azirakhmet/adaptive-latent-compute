"""RQ3 CPU smoke test: tiny random Ouro (real tokenizer) through RL training and the episode harness, Sokoban.

Exercises the full production path (curriculum -> loop-1 features -> sampled depths -> per-depth batched greedy
generation -> env -> reward − λ·C -> group advantages -> update -> checkpoint -> argmax eval). Numbers from a
random model mean nothing; only the plumbing is checked.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq3_depth_controller/scripts"))


@pytest.fixture(autouse=True)
def _need_ouro_dir():
    from alc.paths import get_paths

    p = get_paths().base_models.get("ouro")
    if p is None or not (p / "modeling_ouro.py").is_file():
        pytest.skip("local Ouro dir not available")


def test_train_controller_tiny_then_eval(tmp_path, monkeypatch):
    import eval_policies as ep
    import train_controller as tc

    out = tmp_path / "run"
    cfg = "experiments/rq3_depth_controller/configs/pilot_sokoban_lam0.1.yaml"
    assert tc.main(["--config", cfg, "--tiny", "--out", str(out)]) == 0
    logs = [json.loads(l) for l in (out / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in logs] == [1, 2] and all(r["lam"] == 0.1 for r in logs)
    assert all(abs(r["frac_d1"] + r["frac_d2"] + r["frac_d3"] + r["frac_d4"] - 1) < 1e-9 for r in logs)
    roll = [json.loads(l) for l in (out / "rollouts.jsonl").read_text().splitlines()]
    assert len(roll) == 2 * 2 * 2 and all(r["turns"] <= 2 for r in roll)
    assert all(r["reward"] == pytest.approx(r["R_task"] - 0.1 * r["C_compute"]) for r in roll)
    assert all(r["flops_ctrl"] == 0 for r in roll)  # loop 1 shared with generation (R14)
    val = [json.loads(l) for l in (out / "val_log.jsonl").read_text().splitlines()]
    assert [v["step"] for v in val] == [0, 1, 2]
    final = out / "ckpt/final.pt"
    assert final.exists()

    monkeypatch.setattr(ep, "out_root", lambda: tmp_path / "o")
    args = ["episodes", "--env", "sokoban", "--split", "test", "--tiny", "--limit", "1", "--max-turns", "2",
            "--difficulty", "easy", "--policies", "fixed:2", "gate:0.5", "oracle", f"controller:{final}"]
    assert ep.main(args) == 0
    root = tmp_path / "o/episodes_tiny_smoke/test_limit1"
    names = sorted(p.name for p in root.iterdir() if p.is_dir())
    assert names == ["fixed_d2", "gate_0.5", "oracle", "rq3_pilot_sokoban_lam0.1_s0_tiny_argmax"]
    for n in names:
        rows = [json.loads(l) for l in (root / n / "sokoban_easy.jsonl").read_text().splitlines()]
        assert len(rows) == 1 and (root / n / "sokoban_easy.DONE").exists()
    assert (root / "summary_sokoban.csv").exists()
    assert ep.main(args) == 0  # all cells DONE: nothing re-run
