"""RQ2.2 launcher: dry run by default, resume/restart/skip decisions, same overrides for every run."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq2_2_ouro_grpo_rltt/scripts"))

import launch_runs as lr  # noqa: E402


def _ck(root, rid, step, complete=True):
    d = root / f"{rid}_steps" / f"step_{step:04d}"
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_text("x")
    if complete:
        (d / "trainer_state.pt").write_text("x")
    return d


def test_plan_run(tmp_path):
    out, root = tmp_path / "out", tmp_path / "ck"
    assert lr.plan_run(out, root, "r") == ("start", None)
    out.mkdir()
    (out / "train_log.jsonl").write_text("{}\n")
    assert lr.plan_run(out, root, "r") == ("restart", None)
    _ck(root, "r", 25)
    last = _ck(root, "r", 100)
    _ck(root, "r", 125, complete=False)      # crashed while saving
    assert lr.plan_run(out, root, "r") == ("resume", last)
    (out / "summary.json").write_text("{}")
    assert lr.plan_run(out, root, "r")[0] == "skip"


def test_dry_run_is_the_default_and_dirty_tree_is_refused(monkeypatch, capsys, tmp_path):
    def no_spawn(*a, **k):
        raise AssertionError("launched something")

    monkeypatch.setattr(lr, "git", lambda *a: "M x" if a[0] == "status" else "abc")
    monkeypatch.setattr(lr.subprocess, "Popen", no_spawn)
    assert lr.main([]) == 0 and "nothing launched" in capsys.readouterr().out
    assert lr.main(["--go"]) == 2 and "dirty" in capsys.readouterr().out


def test_every_run_gets_the_same_overrides():
    a = lr.parser().parse_args(["--steps", "100", "--set", "batched_generation=true"])
    cmds = [lr.command(Path("/c"), n, a, None) for n in a.runs]
    assert len(cmds) == 4
    assert len({tuple(c[c.index("--steps"):]) for c in cmds}) == 1


def test_failed_run_is_retried_then_the_queue_continues(tmp_path, monkeypatch):
    calls = []

    class R:
        def __init__(self, rc):
            self.returncode = rc

    def fake(cmd, **k):
        name = cmd[cmd.index("--config") + 1]
        calls.append(name)
        return R(1 if "grpo_sokoban" in name else 0)

    monkeypatch.setattr(lr, "run_info", lambda n, s: (n, tmp_path / n, tmp_path / "ck"))
    monkeypatch.setattr(lr.subprocess, "run", fake)
    a = lr.parser().parse_args(["--runs", "grpo_sokoban", "rltt_sokoban", "--retries", "1"])
    assert lr.supervise(a, tmp_path, tmp_path) == 1
    assert len(calls) == 3 and "rltt" in calls[-1]
    assert json.loads((tmp_path / "result.json").read_text()) == {"grpo_sokoban": 1, "rltt_sokoban": 0}


def test_qwen_run_is_queued_with_the_same_overrides(tmp_path):
    """RQ2.1's dense run: its own config and script, same --steps/--set, adapters under <adapters>/rl."""
    from alc.paths import get_paths

    a = lr.parser().parse_args(["--runs", "grpo_sokoban", "rltt_sokoban", "qwen_grpo_sokoban", "--steps", "50",
                                "--set", "val_every=10", "save_every=10"])
    o, _, q = (lr.command(Path("/c"), n, a, None) for n in a.runs)
    assert q[1] == "/c/experiments/rq2_1_qwen_grpo/scripts/run_grpo.py"
    assert q[q.index("--config") + 1] == "experiments/rq2_1_qwen_grpo/configs/grpo_sokoban.yaml"
    assert q[q.index("--steps"):] == o[o.index("--steps"):] + ["ckpt_root=rl"]
    for f in (q[1], q[q.index("--config") + 1]):
        assert (ROOT / Path(f).relative_to("/c") if f.startswith("/c") else ROOT / f).exists()
    rid, out, root = lr.run_info("qwen_grpo_sokoban", None)
    assert rid == "rq21_qwen_grpo_sokoban_curriculum_s0" and out == get_paths().outputs / "rq2_1_qwen_grpo" / rid
    assert root == lr.run_info("grpo_sokoban", None)[2]


def test_qwen_and_ouro_sokoban_differ_only_in_model_memory_and_diagnostics():
    from alc.rl.config import load_config

    over = {"steps": 50, "val_every": 10, "save_every": 10}
    q = load_config("experiments/rq2_1_qwen_grpo/configs/grpo_sokoban.yaml", {**over, "ckpt_root": "rl"}).to_dict()
    o = load_config("experiments/rq2_2_ouro_grpo_rltt/configs/grpo_sokoban.yaml", over).to_dict()
    assert {k for k in o if o[k] != q[k]} <= {"init_policy", "run_id", "study", "notes", "batched_generation",
                                              "rollout_batch_tokens", "grad_probe_every"}


def test_busy_gpu_is_refused(monkeypatch, capsys):
    def no_spawn(*a, **k):
        raise AssertionError("launched something")

    monkeypatch.setattr(lr, "git", lambda *a: "")
    monkeypatch.setattr(lr, "gpu_free_gb", lambda: 12.0)
    monkeypatch.setattr(lr.subprocess, "Popen", no_spawn)
    assert lr.main(["--go"]) == 2 and "12.0 GB free" in capsys.readouterr().out
