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
