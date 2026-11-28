"""RQ4 team rollouts on a tiny random Ouro (CPU): protocol, budget soft cap, validator truth, single-agent equivalence."""
import numpy as np
import pytest
import torch

from alc.controller.baselines import FixedDepth
from alc.controller.policy import ControllerRule, DepthPolicyNet
from alc.controller.rollout import collect_controlled_episodes
from alc.multiagent import roles as R
from alc.multiagent.team import FixedRoleDepths, TeamConfig, TeamRunner, _truth, team_record
from alc.rl.rollout import EnvPool, make_env_factory

INST = [(100000, "easy"), (100001, "medium"), (100002, "easy")]


@pytest.fixture(scope="module")
def eng():
    from alc.controller.testing import tiny_ouro_engine_real_tok

    try:
        return tiny_ouro_engine_real_tok(depth=4, seed=5)
    except FileNotFoundError as e:
        pytest.skip(str(e))


def _pool():
    return EnvPool(make_env_factory("sokoban"))


def test_roles_parse_and_prompts():
    assert R.parse_plan("Up || Right || Right</answer>") == ["Up", "Right", "Right"]
    assert R.parse_move("Left</answer>") == "Left" and R.parse_move("hello") is None
    from alc.sokoban.env import SokobanTask

    t = SokobanTask(strict_seeds=False)
    t.reset(100000, "easy")
    base = t.context()
    ex = R.executor_context(base, ["Up", "Left"], ["Down"])
    assert ex.messages[-1]["content"].startswith(base.messages[-1]["content"])
    assert "Plan from the planner: Up || Left." in ex.messages[-1]["content"] and "rejected: Down" in ex.messages[-1]["content"]
    assert R.executor_context(base, [], []).messages == base.messages  # single agent: identical prompt
    v = R.validator_context(t.obs, 10, "Right")
    assert v.messages[-1]["content"].endswith("Proposed move: Right.") and v.prefill == "<answer>"


def test_fixed_roles_protocol(eng):
    pol = FixedRoleDepths({"planner": 3, "executor": 1, "validator": 2})
    eps = TeamRunner(eng, pol, TeamConfig(max_retries=2), batch_size=8).run(_pool(), INST)
    for ep in eps:
        roles = [t.meta["role"] for t in ep.turns]
        assert roles[0] == "planner" and set(roles) <= {"planner", "executor", "validator"}
        assert all(t.depth == {"planner": 3, "executor": 1, "validator": 2}[t.meta["role"]] for t in ep.turns)
        n_exec = roles.count("executor")
        assert ep.meta["moves"] <= n_exec <= 3 * ep.meta["moves"]  # at most 2 retries per move
        assert ep.meta["retries"] == n_exec - ep.meta["moves"]
        for v in ep.meta["validator"]:
            assert v["verdict"] in R.VERDICTS and isinstance(v["deadlock"], bool)
        assert 0.25 <= ep.meta["C_compute"] <= 1.0 and ep.meta["flops_total"] > 0
        rec = team_record(ep, policy="x")
        assert rec["n_role_turns"]["planner"] >= 1 and "x_pooled" not in str(rec)


def test_single_agent_equals_rq3_rollout(eng):
    a = TeamRunner(eng, FixedRoleDepths({"single": 2}), TeamConfig.single_agent(), batch_size=1).run(_pool(), INST)
    b = collect_controlled_episodes(eng, _pool(), INST, rule=FixedDepth(2), batch_size=1)
    for x, y in zip(a, b):
        assert x.meta["actions"] == [t.action_text for t in y.turns]
        assert x.meta["C_compute"] == pytest.approx(0.5) and x.success == y.success


def test_budget_soft_cap_forces_depth1(eng):
    cfg = TeamConfig(budget=20.0)
    eps = TeamRunner(eng, FixedRoleDepths({"planner": 4, "executor": 4, "validator": 4}), cfg, batch_size=8).run(_pool(), INST[:2])
    for ep in eps:
        forced = [t for t in ep.turns if t.meta["forced"]]
        assert forced and all(t.depth == 1 for t in forced)
        first = next(i for i, t in enumerate(ep.turns) if t.meta["forced"])
        assert all(t.meta["forced"] for t in ep.turns[first:])
        assert ep.turns[first].meta["budget_before"] <= 0 and ep.meta["budget_exhausted_at"] is not None


def test_controller_roles_store_inputs_and_train(eng, tmp_path):
    torch.manual_seed(0)
    net = DepthPolicyNet(hidden_size=32)
    cfg = TeamConfig(budget=200.0)
    runner = TeamRunner(eng, ControllerRule(net, "sample", seed=1), cfg, batch_size=8, store_features=True)
    eps = runner.run(_pool(), INST[:2], group_ids=["g", "g"], lam=0.2)
    t = [t for t in eps[0].turns if not t.meta["forced"]]
    assert t and all("x_pooled" in x.meta and x.meta["x_role"] == R.ROLES[x.meta["role"]] for x in t)
    assert all(0.0 <= x.meta["x_budget"] <= 1.0 for x in t)
    assert eps[0].reward == pytest.approx(eps[0].meta["R_task"] - 0.2 * eps[0].meta["C_compute"])
    from alc.controller.reinforce import reinforce_loss

    loss, m = reinforce_loss(net, eps, [1.0, -1.0], [True, True], eta=0.01)
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in net.parameters())


def test_truth_deadlock_and_correct():
    from alc.checker.sokoban_solver import ACTION_NAMES
    from alc.sokoban.env import SokobanTask

    t = SokobanTask(strict_seeds=False)
    t.reset(100000, "easy")
    opt = {ACTION_NAMES[a] for a in t.solver.optimal_actions(t.state)}
    for m in ("Up", "Down", "Left", "Right"):
        tr = _truth(t, m)
        assert tr["correct"] == (m in opt)
        assert not (tr["correct"] and tr["deadlock"])
    assert t.turn == 0


def test_per_role_engines(eng):
    from alc.controller.testing import tiny_ouro_engine_real_tok

    other = tiny_ouro_engine_real_tok(depth=4, seed=11)
    other.name = "tiny_other"
    a = TeamRunner(eng, FixedRoleDepths({"single": 2}), TeamConfig.single_agent(), batch_size=1,
                   engines={"single": other}).run(_pool(), INST[:2])
    b = collect_controlled_episodes(other, _pool(), INST[:2], rule=FixedDepth(2), batch_size=1)
    c = collect_controlled_episodes(eng, _pool(), INST[:2], rule=FixedDepth(2), batch_size=1)
    for x, y, z in zip(a, b, c):
        assert x.meta["actions"] == [t.action_text for t in y.turns]
    assert any(x.meta["actions"] != [t.action_text for t in z.turns] for x, z in zip(a, c))  # engines really differ
    assert a[0].meta["backbones"]["single"] == "tiny_other" and a[0].meta["backbones"]["planner"] == eng.name
    t = TeamRunner(eng, FixedRoleDepths({"planner": 2, "executor": 2, "validator": 2}), TeamConfig(), batch_size=8,
                   engines={"planner": other, "validator": other}).run(_pool(), INST[:1], max_turns=2)
    assert t[0].meta["backbones"] == {"planner": "tiny_other", "executor": eng.name, "validator": "tiny_other", "single": eng.name}
