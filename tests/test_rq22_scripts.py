"""RQ2.2 post-RL scripts: per-checkpoint result dirs, best selection (G4), label re-sweep guards."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq2_2_ouro_grpo_rltt/scripts"))

import eval_depths as ed  # noqa: E402
import resweep_labels as rl  # noqa: E402
import select_best as sb  # noqa: E402


# ------------------------------------------------------------------ eval_depths
def _args(tmp, *extra):
    return ed.build_parser().parse_args(["--policy", "rl/x", "--label", "grpo_sokoban", "--env", "sokoban", *extra])


def test_labels_never_share_directories_and_are_bound_to_one_policy(tmp_path):
    a, b = ed.label_dirs("grpo_sokoban", "test"), ed.label_dirs("rltt_sokoban", "test")
    assert len({*a, *b, *ed.label_dirs("grpo_sokoban", "val")}) == 6
    for bad in ("", "a/b", "../x"):
        with pytest.raises(ValueError):
            ed.label_dirs(bad, "test")
    (tmp_path / "meta.json").write_text(json.dumps({"policy": "p1"}))
    ed.check_label_policy(tmp_path, "p1")
    with pytest.raises(SystemExit):
        ed.check_label_policy(tmp_path, "p2")


def test_eval_a_commands_cover_depths_and_gates_with_own_results_dir(tmp_path):
    cmds = ed.eval_a_cmds(_args(tmp_path), tmp_path / "res", tmp_path / "raw")
    cells = [(c[c.index("--depth") + 1], c[c.index("--exit-threshold") + 1]) for c in cmds]
    assert cells == [(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0), (4, 0.3), (4, 0.5), (4, 0.7), (4, 0.9)]
    assert all(c[c.index("--results-dir") + 1] == tmp_path / "res" for c in cmds)
    assert len(ed.eval_a_cmds(_args(tmp_path, "--skip-gate", "--depths", "1", "2"), tmp_path, tmp_path)) == 2


def test_eval_b_missing_states_is_reported_not_rebuilt(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ed, "label_dirs", lambda l, s, n=None: (tmp_path / "res", tmp_path / "raw"))
    calls = []
    monkeypatch.setattr(ed, "run", lambda cmd, dry: calls.append(cmd))
    rc = ed.main(["--policy", "p", "--label", "x", "--skip-a", "--states", str(tmp_path / "nope.jsonl")])
    assert rc == 3 and not calls and "MISSING" in capsys.readouterr().out


def test_eval_b_reruns_never_append(tmp_path, monkeypatch):
    states = tmp_path / "s.jsonl"
    states.write_text("{}\n")
    calls = []
    monkeypatch.setattr(ed, "run", lambda cmd, dry: calls.append(cmd))
    args = _args(tmp_path)
    res, raw = tmp_path / "res", tmp_path / "raw"
    cell = raw / "eval_b" / "d1_sokoban"
    cell.mkdir(parents=True)
    (cell / "rq1_turns.jsonl").write_text("partial\n")  # crashed earlier run: no DONE
    ed.run_eval_b_cell(args, res, raw, 1, states, "sokoban")
    assert not (cell / "rq1_turns.jsonl").exists()      # moved aside
    assert any(p.name.startswith("d1_sokoban.old-") for p in cell.parent.iterdir())
    assert (cell / "DONE").exists()
    n = len(calls)
    ed.run_eval_b_cell(args, res, raw, 1, states, "sokoban")
    assert len(calls) == n                               # finished cell is skipped
    ed.run_eval_b_cell(args, res, raw, 1, states, "nestful")
    assert len(calls) == n + 1                           # another env is another cell


def test_failed_eval_b_is_not_marked_done_and_limited_runs_are_separate(tmp_path, monkeypatch):
    def boom(cmd, dry):
        raise RuntimeError("crash")

    monkeypatch.setattr(ed, "run", boom)
    with pytest.raises(RuntimeError):
        ed.run_eval_b_cell(_args(tmp_path), tmp_path / "res", tmp_path / "raw", 1, tmp_path / "s", "sokoban")
    assert not list(tmp_path.rglob("DONE"))
    full, lim = ed.label_dirs("grpo_sokoban", "test"), ed.label_dirs("grpo_sokoban", "test", 5)
    assert not set(full) & set(lim) and lim[0].parent.name == "eval_test_limit5"


# ------------------------------------------------------------------ select_best
def _write_run(out, method, env, final, sft=0.40, n=300, steps=200, finished=True, last_step=None):
    d = out / sb.STUDY / sb.run_id_for(method, env, 0)
    d.mkdir(parents=True)
    (d / "val_log.jsonl").write_text("".join(json.dumps({"step": s, "success_rate": p, "episodes": float(n)}) + "\n"
                                             for s, p in ((0, sft), (last_step or steps, final))))
    if finished:
        (d / "summary.json").write_text(json.dumps({"steps": steps, "checkpoint": f"/ckpt/{method}_{env}"}))


def _cands(out, env="sokoban"):
    return [sb.load_candidate(out, m, env, 0) for m in sb.METHODS]


def test_select_best_clear_winner_and_g4(tmp_path):
    _write_run(tmp_path, "grpo", "sokoban", 0.45)
    _write_run(tmp_path, "rltt", "sokoban", 0.70)
    r = sb.choose(_cands(tmp_path), tmp_path, "sokoban")
    assert r["status"] == "ok" and r["best"]["method"] == "rltt" and not r["tie"]
    assert r["best"]["policy"] == "/ckpt/rltt_sokoban" and r["g4_pass"] and r["g4_significant"]


def test_select_best_fallback_to_sft(tmp_path):
    _write_run(tmp_path, "grpo", "sokoban", 0.39)
    _write_run(tmp_path, "rltt", "sokoban", 0.40)  # equal is not "beats"
    r = sb.choose(_cands(tmp_path), tmp_path, "sokoban")
    assert r["status"] == "g4_fail" and r["best"]["policy"] == "ouro_sft" and not r["g4_pass"]


def _depth12(res, label, vals):
    d = res / "eval_val" / label
    d.mkdir(parents=True)
    rows = "".join(f"ouro_d{k},sokoban,easy,val,100,{v}\n" for k, v in vals.items())
    (d / "episode_summary.csv").write_text("condition,env,difficulty,split,n_episodes,success_rate\n" + rows)


def test_select_best_tie_uses_depths_1_2(tmp_path):
    _write_run(tmp_path, "grpo", "sokoban", 0.52)
    _write_run(tmp_path, "rltt", "sokoban", 0.50)
    r = sb.choose(_cands(tmp_path), tmp_path, "sokoban")
    assert r["tie"] and r["tie_break"].startswith("UNRESOLVED") and r["best"]["method"] == "grpo"
    _depth12(tmp_path, "grpo_sokoban", {1: 0.10, 2: 0.20})
    _depth12(tmp_path, "rltt_sokoban", {1: 0.20, 2: 0.30})
    r = sb.choose(_cands(tmp_path), tmp_path, "sokoban")
    assert r["best"]["method"] == "rltt" and r["tie_break"].startswith("higher")


def test_select_best_unfinished_runs_are_not_eligible(tmp_path):
    _write_run(tmp_path, "grpo", "sokoban", 0.60, finished=False)
    _write_run(tmp_path, "rltt", "sokoban", 0.50)
    r = sb.choose(_cands(tmp_path), tmp_path, "sokoban")
    assert r["status"] == "provisional" and r["best"]["method"] == "rltt" and r["notes"]
    out2 = tmp_path / "b"
    _write_run(out2, "grpo", "sokoban", 0.60, last_step=175)  # last val is not the last step
    c = sb.load_candidate(out2, "grpo", "sokoban", 0)
    assert not c["finished"] and "step 175" in c["reason"]
    assert sb.choose([c], tmp_path, "sokoban")["status"] == "no_finished_runs"


# --------------------------------------------------------------- resweep_labels
def _turn(sh, d, ok, env="sokoban"):
    return {"state_hash": sh, "depth": d, "condition": f"ouro_d{d}", "correct": ok, "env": env, "instance_id": "i",
            "turn_idx": 0, "turn_type": "planning", "difficulty": "easy"}


def test_build_labels_matches_v1_format_and_rejects_duplicates():
    t = {d: [_turn("a", d, d >= 3), _turn("b", d, False)] for d in rl.DEPTHS}
    t[1].append(_turn("c", 1, True))  # only one depth: dropped
    labels = {l["state_hash"]: l for l in rl.build_labels(t)}
    assert set(labels) == {"a", "b"}
    assert labels["a"]["oracle_depth"] == 3 and labels["a"]["correct_at_depth"] == [False, False, True, True]
    assert labels["b"]["oracle_depth"] == "none"
    v1 = json.loads(rl.V1.read_text().splitlines()[0])
    assert list(labels["a"]) == list(v1)
    t[2].append(_turn("a", 2, True))
    with pytest.raises(ValueError):
        rl.build_labels(t)
    with pytest.raises(ValueError):
        rl.build_labels({1: [{**_turn("a", 1, True), "depth": 4}]})


def test_check_states_requires_rq1_frozen_set(tmp_path):
    s, v = tmp_path / "s.jsonl", tmp_path / "v.jsonl"
    v.write_text('{"state_hash": "a"}\n{"state_hash": "b"}\n')
    assert "MISSING" in rl.check_states(s, v)[0]
    s.write_text('{"state_hash": "a"}\n')
    assert "1 v1 states missing" in rl.check_states(s, v)[0]
    s.write_text('{"state_hash": "b"}\n{"state_hash": "a"}\n')
    assert rl.check_states(s, v) == []


def _best(tmp_path, status, **extra):
    p = tmp_path / "best.json"
    p.write_text(json.dumps({"per_env": {"sokoban": {"status": status, "best": {"label": "l", "policy": "p"}, **extra}}}))
    return ["--best", str(p), "--env", "sokoban", "--out", str(tmp_path / "o.jsonl")]


def test_resweep_exits_without_writing_when_it_must(tmp_path, capsys):
    assert rl.main(["--best", str(tmp_path / "none.json")]) == rl.EXIT_MISSING
    assert rl.main(_best(tmp_path, "g4_fail")) == 0 and "labels_v1" in capsys.readouterr().out
    assert rl.main(_best(tmp_path, "provisional")) == rl.EXIT_MISSING
    assert rl.main(_best(tmp_path, "ok", tie_break="UNRESOLVED: x")) == rl.EXIT_MISSING
    assert rl.main(_best(tmp_path, "ok") + ["--states", str(tmp_path / "nope.jsonl")]) == rl.EXIT_MISSING
    assert "not rebuilt" in capsys.readouterr().out
    assert not (tmp_path / "o.jsonl").exists()
