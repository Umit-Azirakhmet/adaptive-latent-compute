"""RQ3: controller net, controller rule, supervised baseline, val labels, tuning scripts (synthetic data)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from alc.controller.baselines import TurnBatch
from alc.controller.features import Loop1Features
from alc.controller.policy import (ControllerRule, DepthPolicyNet, extend_roles, load_controller, save_controller)
from alc.controller.supervised import penalty_grid, targets, train_supervised

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq3_depth_controller/scripts"))


def test_net_shape_params_roundtrip(tmp_path):
    net = DepthPolicyNet()
    assert net.in_dim == 2065
    n = sum(p.numel() for p in net.parameters())
    assert 0.5e6 < n < 0.56e6
    z = net(torch.randn(5, 2048), torch.ones(5), torch.zeros(5, dtype=torch.long))
    assert z.shape == (5, 4)
    p = save_controller(tmp_path / "c.pt", net, {"name": "x"})
    net2, meta = load_controller(p)
    assert meta["name"] == "x"
    x = torch.randn(3, 2048)
    assert torch.equal(net(x, torch.ones(3), torch.zeros(3, dtype=torch.long)),
                       net2(x, torch.ones(3), torch.zeros(3, dtype=torch.long)))
    big = extend_roles(net, 6)
    assert torch.equal(big.role.weight[4], net.role.weight[0]) and torch.equal(big.role.weight[2], net.role.weight[2])
    assert torch.equal(big(x, torch.ones(3), torch.zeros(3, dtype=torch.long)),
                       net(x, torch.ones(3), torch.zeros(3, dtype=torch.long)))


def _batch(n, h=8, seed=0):
    r = np.random.default_rng(seed)
    f = Loop1Features(r.normal(size=(n, h)).astype(np.float32), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n))
    return TurnBatch(f, np.zeros(n), np.ones(n, np.float32), np.zeros(n, np.int64))


def test_controller_rule_modes_and_penalty():
    net = DepthPolicyNet(hidden_size=8)
    b = _batch(200)
    c = ControllerRule(net, "argmax").choose(b)
    assert set(c.depths) <= {1, 2, 3, 4} and np.allclose(c.probs.sum(1), 1, atol=1e-5)
    np.testing.assert_allclose(np.log(c.probs[np.arange(200), c.depths - 1]), c.logp, rtol=1e-5)
    s1 = ControllerRule(net, "sample", seed=1).choose(b).depths
    s2 = ControllerRule(net, "sample", seed=1).choose(b).depths
    assert (s1 == s2).all()
    assert ControllerRule(net, "argmax", depth_penalty=100).choose(b).depths.max() == 1
    with pytest.raises(ValueError):
        ControllerRule(net, "greedy")


def _synthetic(n, seed):
    r = np.random.default_rng(seed)
    y = r.integers(0, 4, n)
    X = r.normal(size=(n, 16)).astype(np.float32)
    X[:, 0] += 3.0 * y  # depth signal
    return X, y


def test_supervised_learns_signal_and_grid():
    X, y = _synthetic(800, 0)
    Xe, ye = _synthetic(200, 1)
    net, hist = train_supervised(X, y, Xe, ye, epochs=60, patience=10, lr=3e-3)
    assert hist["es_acc"][hist["best_epoch"]] > 0.7 and hist["best_es_ce"] == min(hist["es_ce"])
    cad = np.zeros((200, 4), bool)
    cad[np.arange(200), ye] = True
    g = penalty_grid(net, Xe, cad, [0.0, 1.0, 5.0, 50.0])
    md = [x["mean_depth"] for x in g]
    assert md == sorted(md, reverse=True) and md[-1] == 1.0 and g[0]["accuracy"] > 0.7


def test_targets_none_modes():
    L = [{"oracle_depth": 2}, {"oracle_depth": "none"}, {"oracle_depth": 1}]
    k, y = targets(L, "as4")
    assert k == [0, 1, 2] and y.tolist() == [1, 3, 0]
    k, y = targets(L, "drop")
    assert k == [0, 2] and y.tolist() == [1, 0]


def test_val_labels_build_and_roles():
    import build_val_labels as bv

    rows = [{"condition": f"ouro_d{d}", "depth": d, "state_hash": h, "correct": c, "env": "sokoban",
             "instance_id": "sokoban-easy-100000", "turn_idx": 0, "turn_type": "planning", "difficulty": "easy"}
            for h, cs in (("a", [0, 0, 1, 1]), ("b", [0, 0, 0, 0])) for d, c in zip((1, 2, 3, 4), cs)]
    rows.append({**rows[0], "correct": 1})  # duplicate (state, depth): first row wins
    rows += [{**rows[0], "state_hash": "c"}]  # only one depth: skipped
    L = {l["state_hash"]: l for l in bv.build_labels(rows)}
    assert set(L) == {"a", "b"} and L["a"]["oracle_depth"] == 3 and L["b"]["oracle_depth"] == "none"
    roles = [bv.val_role(f"sokoban-easy-{100000 + i}") for i in range(3000)]
    fr = {r: roles.count(r) / 3000 for r in ("tune", "fit", "fit_es")}
    assert abs(fr["tune"] - 1 / 3) < 0.04 and abs(fr["fit_es"] - 1 / 6) < 0.03
    with pytest.raises(ValueError):
        bv.build_labels([{**rows[0], "condition": "ouro_d2"}])


def test_val_score_rows_tiny_engine():
    import build_val_labels as bv
    from run_eval_b import build_sokoban_states

    from alc.controller.testing import tiny_ouro_engine_real_tok

    try:
        eng = tiny_ouro_engine_real_tok(depth=4)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    states = build_sokoban_states("val", limit=1)[:3]
    rows = bv.score_rows(eng, states, 2, batch_size=8, max_batch_tokens=None)
    assert [r["state_hash"] for r in rows] == [s["state_hash"] for s in states]
    assert all(r["condition"] == "ouro_d2" and r["gen_tokens"] <= 16 and r["batched"] for r in rows)
    assert all(r["correct"] is False or r["valid_format"] for r in rows)


def _fake_val(tmp_path, monkeypatch, n=600):
    import eval_policies as ep

    from alc.controller.cache import FeatureCache

    monkeypatch.setattr(ep, "out_root", lambda: tmp_path)
    X, y = _synthetic(n, 3)
    hs = [f"h{i}" for i in range(n)]
    c = FeatureCache(tmp_path / "features" / "val_v1")
    c.init({"backbone": "t", "feature_version": "x"})
    ent = (y + np.random.default_rng(0).random(n)).astype(np.float32)
    c.append(hs, Loop1Features(X, ent, 1 / (1 + ent), np.full(n, 10), np.full(n, 5)))
    import build_val_labels as bv

    lab = tmp_path / "lab.jsonl"
    with open(lab, "w") as f:
        for i, h in enumerate(hs):
            cad = [bool(d >= y[i]) for d in range(4)]
            f.write(json.dumps({"env": "sokoban", "instance_id": f"i{i}", "turn_idx": 0, "turn_type": "routine",
                                "difficulty": "easy", "state_hash": h, "correct_at_depth": cad,
                                "oracle_depth": int(y[i]) + 1, "val_role": bv.val_role(f"i{i}")}) + "\n")
    return lab


def test_train_supervised_script(tmp_path, monkeypatch):
    import train_supervised as ts

    lab = _fake_val(tmp_path, monkeypatch)
    out = tmp_path / "sup.pt"
    assert ts.main(["--env", "sokoban", "--labels", str(lab), "--epochs", "40", "--lr", "3e-3", "--out", str(out)]) == 0
    net, meta = load_controller(out)
    assert meta["n_fit"] > 0 and meta["tune_grid"][0]["accuracy"] > 0.5
    assert (tmp_path / "sup_grid.csv").exists()
    bad = tmp_path / "test_like.jsonl"
    bad.write_text("".join(json.dumps({k: v for k, v in json.loads(l).items() if k != "val_role"}) + "\n"
                           for l in lab.read_text().splitlines()))
    with pytest.raises(SystemExit):
        ts.main(["--env", "sokoban", "--labels", str(bad), "--out", str(out)])


def test_tune_uncertainty_script(tmp_path, monkeypatch):
    import tune_uncertainty as tu

    lab = _fake_val(tmp_path, monkeypatch)
    monkeypatch.setattr(tu, "RESULTS", tmp_path)
    assert tu.main(["--env", "sokoban", "--labels", str(lab), "--targets", "1.5", "3"]) == 0
    rules = json.loads((tmp_path / "uncertainty_rules_sokoban.json").read_text())
    assert [round(r["tune_mean_depth"], 1) for r in rules] == [1.5, 3.0]


def test_val_labels_exclude_states_identical_to_test(tmp_path, monkeypatch):
    import build_val_labels as bv

    monkeypatch.setattr(bv, "val_dir", lambda: tmp_path)
    t = tmp_path / "sokoban_batched" / "rq3_val_turns.jsonl"
    t.parent.mkdir(parents=True)
    rows = [{"condition": f"ouro_d{d}", "depth": d, "state_hash": h, "correct": d >= 3, "env": "sokoban",
             "instance_id": "sokoban-easy-1", "turn_idx": 0, "turn_type": "planning", "difficulty": "easy"}
            for h in ("keep", "dup") for d in (1, 2, 3, 4)]
    t.write_text("".join(json.dumps(r) + "\n" for r in rows))
    test = tmp_path / "test.jsonl"
    test.write_text(json.dumps({"state_hash": "dup"}) + "\n")
    out = tmp_path / "val.jsonl"
    assert bv.main(["labels", "--out", str(out), "--test-labels", str(test)]) == 0
    got = [json.loads(l)["state_hash"] for l in out.read_text().splitlines()]
    assert got == ["keep"]
    assert json.loads((tmp_path / "val_meta.json").read_text())["excluded_identical_to_test"] == 1
