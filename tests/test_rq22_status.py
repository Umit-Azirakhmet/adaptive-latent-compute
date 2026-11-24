"""RQ2.2 status script: states, time left, warnings (synthetic logs; no GPU)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq2_2_ouro_grpo_rltt/scripts"))

import launch_runs as lr  # noqa: E402
import status_runs as st  # noqa: E402

ARGV = ["--runs", "grpo_sokoban", "rltt_sokoban", "qwen_grpo_sokoban", "--steps", "50", "--set", "val_every=10", "save_every=10", "--go"]


def row(step, phase=0, step_s=300.0, **k):
    return {"step": step, "phase": phase, "step_s": step_s, "update/grad_norm": 0.5, **k}


def write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def launch(tmp_path, monkeypatch):
    d = tmp_path / "launch" / "20261123-190000"
    d.mkdir(parents=True)
    (d / "launch.json").write_text(json.dumps({"argv": ARGV}))
    real = lr.run_info
    monkeypatch.setattr(lr, "run_info", lambda n, s: (real(n, s)[0], tmp_path / real(n, s)[0], tmp_path / "rl"))
    return d


def proc(d, name):
    return (7, f"python {d}/code/experiments/x/run.py --config {lr.entry(name)[2]} --steps 50")


def test_states_and_report(launch, tmp_path, monkeypatch):
    g, r = (lr.run_info(n, None)[0] for n in ("grpo_sokoban", "rltt_sokoban"))
    write(tmp_path / g / "train_log.jsonl", [row(i + 1) for i in range(50)])
    (tmp_path / g / "summary.json").write_text("{}")
    write(tmp_path / r / "train_log.jsonl", [row(1), row(2)])
    write(tmp_path / r / "val_log.jsonl", [{"step": 0, "success_rate": 0.4, "success_rate/easy": 0.7, "val_time_s": 600.0}])
    with open(tmp_path / r / "train_log.jsonl", "a") as f:
        f.write('{"step": 3, "pha')  # half-written line
    (launch / f"{r}.log").write_text("step 2/50")
    monkeypatch.setattr(st, "processes", lambda: [(5, f"python launch_runs.py --supervise {launch}"), proc(launch, "rltt_sokoban")])
    txt = st.report(launch)
    states = {l.split()[0]: l.split()[1] for l in txt.splitlines() if l[:1].isalpha() and l.split()[0] in
              ("grpo_sokoban", "rltt_sokoban", "qwen_grpo_sokoban")}
    assert states == {"grpo_sokoban": "FINISHED", "rltt_sokoban": "RUNNING", "qwen_grpo_sokoban": "WAITING"}
    assert "step 2/50" in txt and "validations 1/6" in txt and "supervisor pid 5" in txt and "val @ step   0: 40.0%" in txt


def test_failed_and_stopped(launch, monkeypatch):
    rid = lr.run_info("grpo_sokoban", None)[0]
    (launch / f"{rid}.log").write_text("x\ntorch.OutOfMemoryError: CUDA out of memory\n")
    monkeypatch.setattr(st, "processes", lambda: [])
    txt = st.report(launch)
    assert "grpo_sokoban         STOPPED" in txt and "queue NOT RUNNING" in txt and "OutOfMemoryError" in txt
    (launch / "result.json").write_text(json.dumps({"grpo_sokoban": 1}))
    assert "grpo_sokoban         FAILED" in st.report(launch)


def test_time_left_uses_measured_steps_then_scales_later_phases():
    from alc.rl.config import load_config

    cfg = load_config("experiments/rq2_2_ouro_grpo_rltt/configs/grpo_sokoban.yaml", {"steps": 50, "val_every": 10})
    assert st.val_steps(cfg) == [0, 10, 20, 30, 40, 50]
    assert [sum(st.phase_of(cfg, s) == k for s in range(50)) for k in range(3)] == [15, 20, 15]
    est = {"phases": [{"step_s_low": x, "step_s_high": x} for x in (100.0, 200.0, 300.0)], "val_s_each": 50.0}
    assert st.time_left(cfg, [], [], est) == 15 * 100 + 20 * 200 + 15 * 300 + 6 * 50
    train = [row(i + 1, step_s=10.0) for i in range(5)]
    val = [{"step": 0, "val_time_s": 7.0, "loop/readout_s": 3.0}]
    assert st.time_left(cfg, train, val, est) == pytest.approx(10 * 10 + 20 * 20 + 15 * 30 + 5 * 10)
    assert st.time_left(cfg, [], [], None) is None


def test_warnings():
    assert any("non-finite" in w for w in st.warnings([row(3, **{"update/kl": float("nan")})], "", 1, True))
    assert any("no log output" in w for w in st.warnings([], "", 99, True))
    assert st.warnings([row(3)], "", 1, True) == []


def test_nothing_launched(tmp_path, monkeypatch, capsys):
    class P:
        outputs = tmp_path

    monkeypatch.setattr(st, "get_paths", lambda: P)
    assert st.main([]) == 1 and "nothing has been launched" in capsys.readouterr().out
