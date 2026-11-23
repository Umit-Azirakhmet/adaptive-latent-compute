"""RQ2.2 collector / figures / tables on synthetic logs in a temp dir (nothing is written to results/)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments/rq2_2_ouro_grpo_rltt"
for sub in ("scripts", "analysis"):
    sys.path.insert(0, str(STUDY / sub))

import collect_results as cr  # noqa: E402
import depth_table as dt  # noqa: E402


def _load(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"rq22_{name}", STUDY / "analysis" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(root, rid, loss, env="sokoban", weights=None, final=0.6, finished=True):
    d = root / rid
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"loss": loss, "loss_kwargs": {"weights": weights} if weights else {},
                                               "env": env, "seed": 0, "tasks_per_step": 16, "group_size": 8}))
    tr = [{"step": s, "episodes_seen": 128 * s, "train/reward_mean": 0.1 * s, "train/reward_var": 1.0,
           "train/echo_trap_rate": 0.0, "train/episodes": 128.0, "train/flops_mean": 2.0, "update/entropy": 1.0,
           "update/grad_norm": 1.0, "update/kl": 0.01, "grpo/zero_var_frac": 0.1, "update/pg_loss_loop1": 0.5,
           "update/gradnorm_loop2": 0.3, "rollout_s": 36.0} for s in (1, 2)]
    va = [{"step": s, "episodes_seen": 128 * s, "success_rate": p, "loop/agree_loop1": 0.5, "loop/acc_loop1": 0.4,
           "loop/readout_s": 1.0} for s, p in ((0, 0.4), (2, final))]
    for f, rows in (("train_log.jsonl", tr), ("val_log.jsonl", va)):
        (d / f).write_text("".join(json.dumps(r) + "\n" for r in rows))
    if finished:
        (d / "summary.json").write_text(json.dumps({"gpu": "g", "wall_clock_h": 1.0}))


def test_collect_and_methods(tmp_path):
    _run(tmp_path, "rq22_a", "grpo")
    _run(tmp_path, "rq22_b", "rltt", weights="exit_pdf", final=0.3)
    _run(tmp_path, "rq22_c", "rltt", weights="linear", finished=False)
    assert cr.method_of({"loss": "rltt", "loss_kwargs": {"weights": "uniform"}}) == "rltt_uniform"
    assert cr.method_of({"loss": "rltt"}) == "rltt"
    _run(tmp_path, "rq22_d_smoke", "grpo")
    _run(tmp_path, "rq22_e_fullstep", "grpo")
    curves, loops, stab, compute = cr.collect_runs(tmp_path)
    assert [s["method"] for s in stab] == ["grpo", "rltt", "rltt_linear"]  # smoke / fullstep excluded
    assert len(curves) == 9 and curves[0]["step"] == 0 and curves[2]["val/success_rate"] == 0.6
    assert stab[0]["episodes_to_90pct_final"] == 256
    assert stab[1]["episodes_to_90pct_final"] is None   # did not improve over SFT
    assert stab[2]["episodes_to_90pct_final"] is None   # unfinished
    assert compute[0]["rollout_flops"] == 2 * 128 * 2.0 and compute[0]["val_h"] == pytest.approx(2 / 3600)
    got = {(r["source"], r["metric"], r["loop"]) for r in loops}
    assert got == {("update", "pg_loss", 1), ("update", "gradnorm", 2), ("val", "agree", 1), ("val", "acc", 1)}


def _cell(label, cond, env, diff, p, n=100):
    return {"label": label, "condition": cond, "env": env, "difficulty": diff, "split": "test", "n_episodes": float(n),
            "success_rate": p, "mean_flops": 1e9}


def test_pooling_needs_all_difficulties_and_right_env():
    diffs = ("easy", "medium", "hard")
    dep = [_cell("grpo_sokoban", "ouro_d4", "sokoban", d, p) for d, p in zip(diffs, (0.6, 0.3, 0.0))]
    dep += [_cell("rltt_sokoban", "ouro_d4", "sokoban", d, 0.5) for d in diffs[:2]]         # incomplete
    dep += [_cell("grpo_sokoban", "ouro_d4", "nestful", d, 0.5) for d in ("2", "3", "4+")]  # other env: not a main run
    dep += [_cell("grpo_sokoban", "ouro_gate_0.5", "sokoban", d, 0.9) for d in diffs]
    rq1 = [{**_cell("x", "ouro_d4", "sokoban", d, 0.2)} for d in diffs]
    rq1 += [{**_cell("x", "ouro_d4_constrained", "sokoban", d, 0.9)} for d in diffs]
    t = dt.pooled_by_depth(dep, rq1)
    assert {(r["model"], r["env"], r["source"]) for r in t} == {("Ouro GRPO", "sokoban", "rq2_2"), ("Ouro SFT", "sokoban", "rq1")}
    g = next(r for r in t if r["model"] == "Ouro GRPO")
    assert g["success"] == pytest.approx(0.3) and g["lo"] < 0.3 < g["hi"] and g["n"] == 300


def test_figures_and_tables_run_on_synthetic_data_and_on_nothing(tmp_path, monkeypatch, capsys):
    mf, mt = _load("make_figures"), _load("make_tables")
    for m in (mf, mt):
        monkeypatch.setattr(m, "RES", tmp_path / "results")
    monkeypatch.setattr(mf, "FIG", tmp_path / "fig")
    monkeypatch.setattr(mt, "TAB", tmp_path / "tab")
    mf.main()
    mt.main()
    assert "skip rq22_learning_curves" in capsys.readouterr().out and not (tmp_path / "fig").exists()
    out = tmp_path / "outputs"
    for env in ("sokoban", "nestful"):
        _run(out, f"rq22_g_{env}", "grpo", env)
        _run(out, f"rq22_r_{env}", "rltt", env, weights="exit_pdf")
    curves, loops, stab, compute = cr.collect_runs(out)
    dep = [_cell(f"{m}_sokoban", f"ouro_d{k}", "sokoban", d, 0.1 * k) for m in ("grpo", "rltt") for k in (1, 2, 3, 4)
           for d in ("easy", "medium", "hard")]
    for name, rows in (("train_curves", curves), ("per_loop_curves", loops), ("stability_summary", stab),
                       ("compute_used", compute), ("depth_after_rl", dep)):
        cr.write_csv(tmp_path / "results" / f"{name}.csv", rows)
    mf.main()
    mt.main()
    stems = {p.stem for p in (tmp_path / "fig").glob("*.pdf")}
    assert stems == {"rq22_learning_curves", "rq22_stability", "rq22_per_loop_accuracy", "rq22_loop_agreement",
                     "rq22_depth_curves_before_after"}
    tabs = {p.stem for p in (tmp_path / "tab").glob("*.tex")}
    assert tabs == {"rq22_main_comparison", "rq22_stability", "rq22_depth_after_rl", "rq22_compute_used"}
    tex = (tmp_path / "tab" / "rq22_main_comparison.tex").read_text()
    assert "0.400 [" in tex and r"Episodes to 90\% (sokoban)" in tex
