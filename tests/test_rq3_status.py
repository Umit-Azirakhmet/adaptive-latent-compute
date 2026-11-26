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
