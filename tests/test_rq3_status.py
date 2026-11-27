"""RQ3 status script: reads pipeline/RL dirs without touching them."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq3_depth_controller/scripts"))

import status  # noqa: E402


def test_status_on_fake_dirs(tmp_path, capsys):
    p = tmp_path / "pipeline_sweep_sokoban"
    p.mkdir()
    (p / "events.log").write_text("[t] START a\n")
    (p / "status.json").write_text(json.dumps({"a": {"status": "running", "attempts": 1}}))
    r = tmp_path / "rl/run1"
    r.mkdir(parents=True)
    (r / "config.json").write_text(json.dumps({"steps": 10, "val_every": 5}))
    row = {"step": 2, "t_step_s": 100.0, "success": 0.5, "C_compute": 0.8, "mean_depth": 3.2, "entropy": 1.1,
           "zero_var_frac": 0.0, **{f"frac_d{k}": 0.25 for k in (1, 2, 3, 4)}}
    (r / "train_log.jsonl").write_text(json.dumps({**row, "step": 1}) + "\n" + json.dumps(row) + "\n{partial")
    (r / "val_log.jsonl").write_text(json.dumps({"step": 0, "val/success": 0.4, "val/C_compute": 1.0,
                                                 "val/mean_depth": 4.0, "val_s/success": 0.38,
                                                 "val_s/C_compute": 0.8, "val_s/mean_depth": 3.2}) + "\n")
    e = status.run_eta(r)
    assert e["step"] == 2 and e["median_step_s"] == 100 and e["eta_s"] == 100 * 8 + 2 * 150
    assert status.main(["--outputs", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "step 2/10" in out and "sample" in out and "pipeline_sweep_sokoban" in out


def test_progress_helpers(tmp_path):
    assert status.bar(0.5, 10).startswith("[#####-----]")
    names = status.policy_names(["fixed:2", "gate:0.3", "oracle", "controller:/x/a_step30.pt:sample",
                                 "controller:/x/b.pt:argmax:0.5"])
    assert names == ["fixed_d2", "gate_0.3", "oracle", "a_step30_sample", "b_argmax_b0.5"]
    root = tmp_path / "episodes/test/a_step30_sample"
    root.mkdir(parents=True)
    (root / "sokoban_easy.DONE").write_text("300 episodes in 120s\n")
    ep = status.eval_progress(["x", "--split", "test", "--policies", "controller:/x/a_step30.pt:sample"], tmp_path)
    assert ep["done"] == 1 and ep["total"] == 3 and ep["eta_s"] == 240


def test_watchdog_restarts_and_stops(tmp_path, monkeypatch):
    import watchdog as wd

    d = tmp_path / "pipe"
    monkeypatch.setattr(wd, "pipe_dir", lambda s: d)
    d.mkdir()
    ev = d / "events.log"
    ev.write_text("[t] PIPELINE START\n")
    state = {"alive": False, "starts": 0}

    def start():
        state["starts"] += 1
        if state["starts"] == 1:  # first runner fails a step and exits
            ev.write_text(ev.read_text() + "[t] PIPELINE FAILED: not done ['x']\n")
        else:  # second one finishes
            ev.write_text(ev.read_text() + "[t] PIPELINE DONE\n")
        return 100 + state["starts"]

    assert wd.main(["--set", "x", "--interval", "0"], sleep=lambda s: None, alive=lambda: False, start=start) == 0
    assert state["starts"] == 2
    log = (d / "watchdog.log").read_text()
    assert "restarts after failure: 1" in log and "pipeline done" in log


def test_watchdog_gives_up_and_waits_on_busy_gpu(tmp_path, monkeypatch):
    import watchdog as wd

    d = tmp_path / "pipe"
    monkeypatch.setattr(wd, "pipe_dir", lambda s: d)
    d.mkdir()
    (d / "events.log").write_text("[t] PIPELINE FAILED: not done ['x']\n")
    (d / "runner.out").write_text("GPU already has 70000 MiB in use; refusing (use --force-gpu)\n")
    slept, starts = [], []
    rc = wd.main(["--set", "x", "--interval", "0", "--max-restarts", "1", "--gpu-wait", "7"], sleep=slept.append,
                 alive=lambda: False, start=lambda: starts.append(1) or 1)
    assert rc == 1 and 7 in slept and len(starts) == 1
    assert "GPU busy" in (d / "watchdog.log").read_text()


def test_watchdog_waits_for_previous_set(tmp_path, monkeypatch):
    import watchdog as wd

    dirs = {"prev": tmp_path / "prev", "x": tmp_path / "x"}
    for d in dirs.values():
        d.mkdir()
    monkeypatch.setattr(wd, "pipe_dir", lambda s: dirs[s])
    monkeypatch.setattr(wd, "runner_alive", lambda s: True)
    monkeypatch.setattr(wd, "watchdog_alive", lambda s: True)
    (dirs["prev"] / "events.log").write_text("[t] START a\n")
    calls = []

    def sleep(s):
        calls.append(s)
        if len(calls) == 3:  # the previous pipeline finishes while we wait
            (dirs["prev"] / "events.log").write_text("[t] PIPELINE DONE\n")

    def start():
        (dirs["x"] / "events.log").write_text("[t] PIPELINE DONE\n")
        return 1

    assert wd.main(["--set", "x", "--after", "prev", "--interval", "0"], sleep=sleep, alive=lambda: False,
                   start=start) == 0
    assert len(calls) >= 3 and "prev finished" in (dirs["x"] / "watchdog.log").read_text()


def test_night_set_paths_consistent():
    import run_pipeline as rp

    st = rp.STEP_SETS["night"]()
    assert [s.name for s in st][0] == "eval_supervised" and len(st) == 7
    for s in st:
        for c in s.cmds:
            for x in c:
                if x.startswith("controller:experiments/rq3_depth_controller/results/supervised"):
                    assert (ROOT / x.split(":")[1]).exists()
                if x.endswith(".yaml"):
                    assert (ROOT / x).exists()
    # eval steps point at <run_id>_best.pt, with the run_id train_controller derives from the config
    import train_controller as tc

    for s in st:
        if s.name.startswith("train_"):
            cfg = tc.load_cfg(s.cmds[0][-1])
            ev = next(e for e in st if e.name == "eval_" + s.name[len("train_"):])
            assert any(f"{cfg['run_id']}_best.pt" in x for x in ev.cmds[0])
