"""RQ3 REINFORCE on depth choices: gradient sign, zero-variance groups, toy bandits, resume, schedule."""
import json

import numpy as np
import pytest
import torch

from alc.controller.policy import DepthPolicyNet, load_controller
from alc.controller.reinforce import ControllerTrainer, eta_at, reinforce_loss, step_metrics
from alc.interfaces.trainer import Episode, TurnSample

H = 8


def _ep(depths, x, reward, success=False, gid="g"):
    turns = [TurnSample(context=None, action_ids=[], action_text="", depth=d,
                        info={"turn_type": "routine"}, meta={"x_pooled": x[k], "x_budget": 1.0, "x_role": 0, "generated_tokens": 4, "prompt_tokens": 10})
             for k, d in enumerate(depths)]
    return Episode(instance_id="i", turns=turns, reward=reward, success=success, group_id=gid,
                   meta={"C_compute": float(np.mean(depths)) / 4, "flops_total": 1.0, "flops_ctrl": 0.0, "R_task": reward})


def test_gradient_increases_logp_of_positive_advantage():
    torch.manual_seed(0)
    net = DepthPolicyNet(hidden_size=H)
    x = np.random.default_rng(0).normal(size=(2, H)).astype(np.float32)
    ep_pos, ep_neg = _ep([1, 1], x, 1.0), _ep([4, 4], x, 0.0)

    def lp(d):
        z = net(torch.tensor(x), torch.ones(2), torch.zeros(2, dtype=torch.long))
        return float(torch.log_softmax(z, -1)[:, d - 1].sum())

    before1, before4 = lp(1), lp(4)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    loss, m = reinforce_loss(net, [ep_pos, ep_neg], [1.0, -1.0], [True, True], eta=0.0)
    loss.backward()
    opt.step()
    assert lp(1) > before1 and lp(4) < before4 and m["episodes_kept"] == 2


def test_zero_variance_group_gives_no_policy_gradient():
    net = DepthPolicyNet(hidden_size=H)
    x = np.ones((1, H), np.float32)
    loss, m = reinforce_loss(net, [_ep([2], x, 0.5), _ep([3], x, 0.5)], [0.0, 0.0], [False, False], eta=0.0)
    loss.backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in net.parameters())
    assert m["episodes_kept"] == 0


def test_eta_schedule():
    assert eta_at(0, 100) == 0.01 and eta_at(50, 100) == pytest.approx(0.005) and eta_at(100, 100) == 0
    assert eta_at(30, 100, decay_until=0.3) == 0


def _bandit_collect(reward_of_depth, rng):
    def collect(rule, instances, group_ids):
        from alc.controller.baselines import TurnBatch
        from alc.controller.features import Loop1Features

        n = len(instances)
        x = rng.normal(size=(n, H)).astype(np.float32)
        b = TurnBatch(Loop1Features(x, np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)), np.zeros(n),
                      np.ones(n, np.float32), np.zeros(n, np.int64))
        d = rule.choose(b).depths
        eps = []
        for k in range(n):
            r, s = reward_of_depth(int(d[k]))
            e = _ep([int(d[k])], x[k:k + 1], r, s, None if group_ids is None else group_ids[k])
            e.meta["difficulty"] = "easy"
            eps.append(e)
        return eps
    return collect


@pytest.mark.parametrize("lam,expect_low", [(0.4, True), (0.0, False)])
def test_toy_bandit_lambda_moves_depth(tmp_path, lam, expect_low):
    """Task succeeds iff d >= 2. λ=0.4: d=2 is best (cheapest success); λ=0: d in {2,3,4} tie, d=1 is avoided."""
    rng = np.random.default_rng(0)
    collect = _bandit_collect(lambda d: ((1.0 if d >= 2 else 0.0) - lam * d / 4, d >= 2), rng)
    cfg = {"lam": lam, "steps": 150, "tasks_per_step": 8, "group_size": 8, "lr": 3e-3, "eta0": 0.01,
           "val_every": 1000, "save_every": 1000, "val_at_start": False, "keep_rollouts": False, "seed": 0}
    tr = ControllerTrainer(cfg, collect, lambda step, n: [(0, "easy")] * n, tmp_path, hidden_size=H,
                           log=lambda *a, **k: None)
    tr.train()
    logs = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    last = logs[-10:]
    f1 = np.mean([r["frac_d1"] for r in last])
    f2 = np.mean([r["frac_d2"] for r in last])
    assert f1 < 0.05
    if expect_low:
        assert f2 > 0.8
    assert logs[0]["frac_d1"] > f1


def test_resume_trims_logs_and_continues(tmp_path):
    rng = np.random.default_rng(1)
    collect = _bandit_collect(lambda d: (float(d == 3), d == 3), rng)
    cfg = {"lam": 0.0, "steps": 4, "tasks_per_step": 2, "group_size": 4, "val_every": 2, "save_every": 2,
           "keep_rollouts": True, "seed": 0}
    val = [(0, "easy")] * 3
    tr = ControllerTrainer({**cfg, "steps": 3}, collect, lambda s, n: [(0, "easy")] * n, tmp_path, hidden_size=H,
                           val_instances=val, log=lambda *a, **k: None)
    tr.train()  # saves last at step 2 and at step 3 (final step)
    (tmp_path / "ckpt/last.pt").unlink()
    (tmp_path / "ckpt/last.opt.pt").unlink()
    import shutil

    shutil.copy(tmp_path / "ckpt/step_0002.pt", tmp_path / "ckpt/last.pt")
    shutil.copy(tmp_path / "ckpt/step_0002.opt.pt", tmp_path / "ckpt/last.opt.pt")
    tr2 = ControllerTrainer(cfg, collect, lambda s, n: [(0, "easy")] * n, tmp_path, hidden_size=H,
                            val_instances=val, log=lambda *a, **k: None)
    final = tr2.train()
    steps = [json.loads(l)["step"] for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert steps == [1, 2, 3, 4]
    assert sorted({json.loads(l)["step"] for l in (tmp_path / "rollouts.jsonl").read_text().splitlines()}) == [1, 2, 3, 4]
    vrows = [json.loads(l) for l in (tmp_path / "val_log.jsonl").read_text().splitlines()]
    assert [v["step"] for v in vrows] == [0, 2, 4]
    assert all("val/success" in v and "val_s/success" in v and "val_s/mean_depth" in v for v in vrows)
    net, meta = load_controller(final)
    assert meta["step"] == 4 and meta["lam"] == 0.0


def test_step_metrics():
    x = np.zeros((3, H), np.float32)
    m = step_metrics([_ep([1, 3], x, 1.0, True), _ep([4], x, 0.0)])
    assert m["success"] == 0.5 and m["frac_d1"] == pytest.approx(1 / 3) and m["depth_t0"] == 2.5 and m["depth_t1"] == 3


# ------------------------------------------------------------------ per-turn credit (R17)
from alc.controller.reinforce import reinforce_turn_loss, sokoban_turn_rewards, turn_rtg_advantages  # noqa: E402


def _sok_ep(turns, success, gid="g", lam=0.0):
    """turns: list of (depth, valid, boxes_before, boxes_after, n_tokens)."""
    ts = []
    for k, (d, valid, b0, b1, n) in enumerate(turns):
        info = {"valid": valid, "boxes_on_target_before": b0, "boxes_on_target_after": b1,
                "success": success and k == len(turns) - 1, "turn_type": "routine"}
        ts.append(TurnSample(context=None, action_ids=[], action_text="", depth=d, info=info,
                             meta={"x_pooled": np.full(H, float(k), np.float32), "generated_tokens": n,
                                   "prompt_tokens": 10}))
    e = Episode(instance_id="i", turns=ts, success=success, group_id=gid)
    from alc.rl.rewards import SokobanReward

    r, _ = SokobanReward()(e)
    tot = sum(t[4] for t in turns)
    c = sum(t[0] * t[4] for t in turns) / (4 * tot)
    e.meta.update({"R_task": r, "C_compute": c, "flops_total": 1.0, "flops_ctrl": 0.0})
    e.reward = r - lam * c
    return e


def test_turn_rewards_sum_and_rtg_g0_equals_episode_reward():
    lam = 0.3
    e = _sok_ep([(3, True, 0, 1, 4), (1, False, 1, 1, 4), (2, True, 1, 0, 4), (4, True, 0, 1, 4)], True, lam=lam)
    assert sum(sokoban_turn_rewards(e)) == pytest.approx(e.meta["R_task"])
    e2 = _sok_ep([(1, True, 0, 0, 4), (1, True, 0, 0, 4)], False, lam=lam)
    adv, st = turn_rtg_advantages([e, e2], ["g", "g"], lam)
    # G_0 of each episode = its reward; turn 0 is credited by the sign of the reward difference
    assert adv[0][0] > 0 > adv[1][0]
    assert len(adv[0]) == 4 and adv[0][2] == 0.0 and adv[0][3] == 0.0  # only one episode reached turns 2-3
    assert st["turn_cells"] == 2


def test_turn_rtg_rejects_mismatched_rewards():
    e = _sok_ep([(2, True, 0, 0, 4)], False)
    e.meta["R_task"] = 5.0
    with pytest.raises(ValueError):
        turn_rtg_advantages([e, e], ["g", "g"], 0.1)


def test_turn_credit_keeps_depth_where_it_matters(tmp_path):
    """Two turns; success iff turn-0 depth >= 3; turn-1 depth only costs compute. Per-turn credit must keep turn 0 deep
    (episode-level credit lets d=1 leak into turn 0 over time: the sweep's collapse mode). Neither method reliably
    cuts turn-1 depth within this budget (recorded in DECISIONS R17), so that is not asserted."""
    lam = 0.3
    rng = np.random.default_rng(0)

    def collect(rule, instances, group_ids):
        from alc.controller.baselines import TurnBatch
        from alc.controller.features import Loop1Features

        n = len(instances)
        eps = []
        for k in range(n):
            ds = []
            for t in range(2):
                # turn features differ in pattern, not by a constant (LayerNorm removes constants)
                x = (np.tile([1.0, -1.0], H // 2) * (1 if t == 0 else -1)).astype(np.float32)[None] + \
                    rng.normal(0, 0.05, (1, H)).astype(np.float32)
                b = TurnBatch(Loop1Features(x, np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1)), np.zeros(1),
                              np.ones(1, np.float32), np.zeros(1, np.int64))
                ds.append(int(rule.choose(b).depths[0]))
            ok = ds[0] >= 3
            e = _sok_ep([(ds[0], True, 0, 0, 4), (ds[1], True, 0, 1 if ok else 0, 4)], ok,
                        None if group_ids is None else group_ids[k], lam=lam)
            e.meta["difficulty"] = "easy"
            eps.append(e)
        return eps

    cfg = {"lam": lam, "steps": 150, "tasks_per_step": 8, "group_size": 8, "lr": 3e-3, "eta0": 0.01,
           "advantage": "turn_rtg", "val_every": 1000, "save_every": 1000, "val_at_start": False,
           "keep_rollouts": False, "seed": 0}
    tr = ControllerTrainer(cfg, collect, lambda s, n: [(0, "easy")] * n, tmp_path, hidden_size=H,
                           log=lambda *a, **k: None)
    tr.train()
    x0 = torch.tensor(np.tile([1.0, -1.0], H // 2), dtype=torch.float32)
    with torch.no_grad():
        p = torch.softmax(tr.net(torch.stack([x0, -x0]), torch.ones(2), torch.zeros(2, dtype=torch.long)), -1)
    assert float(p[0, 2:].sum()) > 0.95, p


def test_best_checkpoint_skips_step0_and_tracks_score(tmp_path):
    rng = np.random.default_rng(2)
    collect = _bandit_collect(lambda d: (float(d >= 2), d >= 2), rng)
    cfg = {"lam": 0.1, "steps": 4, "tasks_per_step": 2, "group_size": 4, "val_every": 2, "save_every": 2,
           "keep_rollouts": False, "seed": 0, "val_modes": ["argmax"]}
    tr = ControllerTrainer(cfg, collect, lambda s, n: [(0, "easy")] * n, tmp_path, hidden_size=H,
                           val_instances=[(0, "easy")] * 4, log=lambda *a, **k: None)
    tr.train()
    rows = [json.loads(l) for l in (tmp_path / "val_log.jsonl").read_text().splitlines()]
    assert "val/score" not in rows[0] and all("val/score" in r for r in rows[1:])
    assert rows[1].get("val/new_best") and (tmp_path / "ckpt/best.pt").exists()
    net, meta = load_controller(tmp_path / "ckpt/best.pt")
    best_row = max(rows[1:], key=lambda r: r["val/score"])
    assert meta["step"] == best_row["step"] or best_row["val/score"] == rows[1]["val/score"]


def test_episode_scale_keeps_late_cost_only_advantages_small():
    """R18: two episodes solve at turn 1; two fail and run 4 turns differing only in late depth (compute cost).
    Turn-scale normalisation makes the late cost gap a ±0.7 advantage; episode scale keeps it small."""
    lam = 0.3
    win = [(3, True, 0, 0, 4), (3, True, 0, 1, 4)]
    lose_a = [(3, True, 0, 0, 4), (3, True, 0, 0, 4), (1, True, 0, 0, 4), (1, True, 0, 0, 4)]
    lose_b = [(3, True, 0, 0, 4), (3, True, 0, 0, 4), (4, True, 0, 0, 4), (4, True, 0, 0, 4)]
    eps = [_sok_ep(win, True, lam=lam), _sok_ep(win, True, lam=lam), _sok_ep(lose_a, False, lam=lam),
           _sok_ep(lose_b, False, lam=lam)]
    g = ["g"] * 4
    a_turn, _ = turn_rtg_advantages(eps, g, lam, scale="turn")
    a_ep, _ = turn_rtg_advantages(eps, g, lam, scale="episode")
    assert abs(a_turn[2][3]) > 0.5  # late turn, failing episodes only: blown up to unit scale
    assert abs(a_ep[2][3]) < 0.1 * abs(a_turn[2][3])
    assert a_ep[0][0] > 0 > a_ep[2][0]  # the turn that decides success keeps a clear sign
    with pytest.raises(ValueError):
        turn_rtg_advantages(eps, g, lam, scale="nope")
