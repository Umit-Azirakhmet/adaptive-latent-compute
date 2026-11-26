"""RQ3 pipeline runner: retries, resume via DONE markers, failure propagation, dependencies across lanes."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq3_depth_controller/scripts"))

import run_pipeline as rp  # noqa: E402

PY = sys.executable


def _flaky(tmp, name, fail_times):
    """Command that fails `fail_times` times (counter file), then succeeds."""
    c = tmp / f"{name}.count"
    code = (f"import pathlib,sys; p=pathlib.Path(r'{c}'); n=int(p.read_text()) if p.exists() else 0; "
            f"p.write_text(str(n+1)); sys.exit(1 if n < {fail_times} else 0)")
    return [PY, "-c", code]


def _p(tmp, steps, **kw):
    return rp.Pipeline(steps, tmp / "pipe", backoff_s=0, poll_s=0.05, env=None, cwd=tmp, **kw)


def test_retry_then_success_and_resume_skips_done(tmp_path):
    steps = [rp.Step("a", "A", [_flaky(tmp_path, "a", 1)]), rp.Step("b", "A", [_flaky(tmp_path, "b", 0)])]
    assert _p(tmp_path, steps, max_attempts=3).run() == 0
    assert (tmp_path / "a.count").read_text() == "2" and (tmp_path / "pipe/a.DONE").exists()
    st = json.loads((tmp_path / "pipe/status.json").read_text())
    assert st["a"]["attempts"] == 2 and st["b"]["status"] == "done"
    assert _p(tmp_path, steps).run() == 0
    assert (tmp_path / "a.count").read_text() == "2"  # not re-run
    ev = (tmp_path / "pipe/events.log").read_text()
    assert "FAIL a rc=1" in ev and "RETRY a" in ev and "PIPELINE DONE" in ev


def test_give_up_skips_rest_of_lane_and_dependents_then_resume(tmp_path):
    steps = [rp.Step("a", "A", [_flaky(tmp_path, "a", 5)]), rp.Step("a2", "A", [_flaky(tmp_path, "a2", 0)]),
             rp.Step("b", "B", [_flaky(tmp_path, "b", 0)]),
             rp.Step("c", "C", [_flaky(tmp_path, "c", 0)], deps=["a", "b"], gpu=False)]
    assert _p(tmp_path, steps, max_attempts=2).run() == 1
    st = json.loads((tmp_path / "pipe/status.json").read_text())
    assert [st[k]["status"] for k in ("a", "a2", "b", "c")] == ["failed", "skipped", "done", "skipped"]
    assert not (tmp_path / "a2.count").exists() and not (tmp_path / "c.count").exists()
    # resume: a now succeeds (counter 2 -> fails until 5; give 3 more attempts)
    assert _p(tmp_path, steps, max_attempts=4).run() == 0
    assert (tmp_path / "b.count").read_text() == "1"  # done step not re-run
    assert all((tmp_path / f"pipe/{k}.DONE").exists() for k in ("a", "a2", "b", "c"))


def test_multi_command_step_stops_at_first_failure(tmp_path):
    steps = [rp.Step("m", "A", [_flaky(tmp_path, "m1", 0), _flaky(tmp_path, "m2", 9), _flaky(tmp_path, "m3", 0)])]
    assert _p(tmp_path, steps, max_attempts=1).run() == 1
    assert not (tmp_path / "m3.count").exists()


def test_default_steps_are_consistent():
    st = rp.default_steps()
    names = [s.name for s in st]
    assert len(set(names)) == len(names)
    assert all(d in names for s in st for d in s.deps)
    lanes = {s.lane for s in st}
    assert lanes == {"A", "B", "C"}


def test_repair_jsonl(tmp_path):
    import build_val_labels as bv

    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"a": 2}\n{"a": ')
    assert bv.repair_jsonl(p) > 0 and p.read_text() == '{"a": 1}\n{"a": 2}\n'
    assert bv.repair_jsonl(p) == 0 and len(bv.read_jsonl(p)) == 2


def test_nestful_depth_resume_passes_only_unscored(tmp_path, monkeypatch, capsys):
    import build_val_labels as bv

    monkeypatch.setattr(bv, "val_dir", lambda: tmp_path)
    states = [{"env": "nestful", "state_hash": f"h{i}"} for i in range(3)] + [{"env": "sokoban", "state_hash": "s"}]
    bv.states_path().write_text("".join(json.dumps(s) + "\n" for s in states))
    d = tmp_path / "nestful_seq/d2"
    d.mkdir(parents=True)
    (d / "rq1_turns.jsonl").write_text(json.dumps({"state_hash": "h0", "depth": 2}) + "\n" + '{"state_hash": "h1", "de')
    assert bv.main(["nestful-depth", "--depth", "2", "--dry-run"]) == 0
    rem = [json.loads(l)["state_hash"] for l in (d / "remaining_states.jsonl").read_text().splitlines()]
    assert rem == ["h1", "h2"] and (d / "rq1_turns.jsonl").read_text().endswith("\n")
    (d / "rq1_turns.jsonl").write_text("".join(json.dumps({"state_hash": f"h{i}", "depth": 2}) + "\n" for i in range(3)))
    assert bv.main(["nestful-depth", "--depth", "2"]) == 0 and (d / "DONE").exists()


def test_trainer_resume_with_stale_optimizer(tmp_path):
    import numpy as np
    import torch

    from alc.controller.policy import DepthPolicyNet, save_controller
    from alc.controller.reinforce import ControllerTrainer

    cfg = {"lam": 0.0, "steps": 5, "seed": 0}
    save_controller(tmp_path / "ckpt/last.pt", DepthPolicyNet(hidden_size=8), {"step": 3})
    tr = ControllerTrainer(cfg, None, None, tmp_path, hidden_size=8, log=lambda *a, **k: None)
    torch.save({"opt": tr.opt.state_dict(), "step": 2}, tmp_path / "ckpt/last.opt.pt")
    assert tr.try_resume() and tr.step == 3


def test_wait_for_gpu():
    import build_val_labels as bv

    seq = iter([1000, 2000, 50000])
    slept = []
    assert bv.wait_for_gpu(36000, 600, poll_s=30, free_fn=lambda: next(seq), sleep=slept.append)
    assert slept == [30, 30]
    assert not bv.wait_for_gpu(36000, 60, poll_s=30, free_fn=lambda: 10, sleep=lambda s: None)
    assert bv.wait_for_gpu(36000, 0, free_fn=lambda: None)


def test_sweep_set_has_one_lane_per_lambda_and_configs_exist():
    st = rp.STEP_SETS["sweep_sokoban"]()
    assert [s.lane for s in st] == ["L", "L"] and [s.name for s in st][0].endswith("0.1")  # sequential
    for s in st:
        assert (ROOT / s.cmds[0][-1]).exists()
