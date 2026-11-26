"""RQ3: per-row depth rollouts, batch-aware gate loops, online oracle, compute accounting."""
import numpy as np
import pytest

from alc.controller.baselines import DepthChoice, FixedDepth, candidate_correct
from alc.controller.compute import controller_flops, episode_compute
from alc.controller.rollout import collect_controlled_episodes, episode_record
from alc.ouro.flops import OURO_P_BLOCK, c_compute
from alc.rl.rewards import make_reward_fn
from alc.rl.rollout import EnvPool, collect_episodes, make_env_factory

INST = [(100000, "easy"), (100001, "easy"), (100002, "easy"), (100003, "easy")]


@pytest.fixture(scope="module")
def eng():
    from alc.controller.testing import tiny_ouro_engine_real_tok

    try:
        return tiny_ouro_engine_real_tok(depth=4)
    except FileNotFoundError as e:
        pytest.skip(str(e))


class ByInstance:
    """Depth fixed per instance (so it can be compared with a fixed-depth rollout)."""
    needs_features = True
    name = "by_instance"

    def __init__(self, m):
        self.m = m

    def choose(self, batch):
        assert batch.features is not None and len(batch.features) == len(batch)
        return DepthChoice(np.array([self.m[i] for i in batch.meta["instance_id"]]))


def test_mixed_depths_equal_fixed_depth_rollouts(eng):
    pool = EnvPool(make_env_factory("sokoban"))
    m = {f"sokoban-easy-{s}": d for (s, _), d in zip(INST, (1, 2, 3, 4))}
    eps = collect_controlled_episodes(eng, pool, INST, rule=ByInstance(m), max_turns=3, batch_size=1,
                                      store_features=True, reward_fn=make_reward_fn("sokoban"), lam=0.2)
    for ep, inst in zip(eps, INST):
        d = m[ep.instance_id]
        ref = collect_episodes(eng, EnvPool(make_env_factory("sokoban")), [inst], greedy=True, depth=d,
                               batch_size=1, max_turns=3)[0]
        assert [t.action_text for t in ep.turns] == [t.action_text for t in ref.turns]
        assert all(t.depth == d for t in ep.turns)
        assert ep.meta["C_compute"] == pytest.approx(d / 4)
        assert ep.meta["flops_ctrl"] == pytest.approx(sum(controller_flops(t.meta["prompt_tokens"]) for t in ep.turns))
        assert ep.meta["flops_total"] == pytest.approx(ep.meta["flops_gen"] + ep.meta["flops_ctrl"])
        assert ep.turns[0].meta["x_pooled"].shape == (32,)
        assert ep.reward == pytest.approx(ep.meta["R_task"] - 0.2 * ep.meta["C_compute"])
        rec = episode_record(ep, policy="x")
        assert rec["depths_per_turn"] == [d] * len(ep.turns) and "x_pooled" not in str(rec.keys())
    assert eng.depth == 4 and eng.exit_threshold == 1.0


def test_fixed_rule_skips_loop1_pass(eng):
    eps = collect_controlled_episodes(eng, EnvPool(make_env_factory("sokoban")), INST[:2], rule=FixedDepth(2),
                                      max_turns=2)
    assert all(e.meta["flops_ctrl"] == 0 and e.meta["C_compute"] == pytest.approx(0.5) for e in eps)
    assert "entropy" not in eps[0].turns[0].meta


def test_gate_realized_loops_match_sequential_engine(eng):
    thr = 0.5
    eps = collect_controlled_episodes(eng, EnvPool(make_env_factory("sokoban")), INST, gate=thr, max_turns=1,
                                      batch_size=4)
    assert eng.exit_threshold == 1.0  # restored
    eng.set_depth(4, exit_threshold=thr)
    try:
        seen = set()
        for ep in eps:
            t = ep.turns[0]
            ref = eng.generate(t.context, ep_gen(ep), depth=4)
            rl = t.meta["realized_loops"]
            assert len(rl) == t.meta["generated_tokens"]
            assert rl == list(ref.realized_loops or [])[: len(rl)]
            seen.update(rl)
    finally:
        eng.set_depth(4, exit_threshold=1.0)
    cc = [e.meta["C_compute"] for e in eps]
    assert all(0.25 <= c <= 1.0 for c in cc)
    assert all(e.meta["flops_gen"] == pytest.approx(e.turns[0].meta["flops_gen"]) for e in eps)


def ep_gen(ep):
    from alc.rl.rollout import rollout_gen_config
    from alc.sokoban.env import SokobanTask

    t = SokobanTask(strict_seeds=False)
    t.reset(ep.meta["seed"], "easy")
    return rollout_gen_config(t, temperature=0.0, greedy=True)


def test_online_oracle_picks_smallest_correct(eng, monkeypatch):
    import alc.controller.rollout as ro

    monkeypatch.setattr(ro, "candidate_correct", lambda env, text: True)
    eps = collect_controlled_episodes(eng, EnvPool(make_env_factory("sokoban")), INST[:2], oracle=True, max_turns=2)
    assert all(t.depth == 1 and not t.meta["oracle_none"] for e in eps for t in e.turns)
    assert all(t.meta["flops_search"] > t.meta["flops_gen"] for e in eps for t in e.turns)
    assert all(e.meta["flops_total"] == pytest.approx(e.meta["flops_gen"]) for e in eps)
    monkeypatch.setattr(ro, "candidate_correct", lambda env, text: False)
    eps = collect_controlled_episodes(eng, EnvPool(make_env_factory("sokoban")), INST[:1], oracle=True, max_turns=2)
    assert all(t.depth == 4 and t.meta["oracle_none"] for t in eps[0].turns)


def test_exactly_one_mode(eng):
    with pytest.raises(ValueError):
        collect_controlled_episodes(eng, EnvPool(make_env_factory("sokoban")), INST[:1], gate=0.5, oracle=True)


def test_candidate_correct_sokoban_does_not_step():
    from alc.checker.sokoban_solver import ACTION_NAMES
    from alc.sokoban.env import SokobanTask

    t = SokobanTask(strict_seeds=False)
    t.reset(100000, "easy")
    opt = {ACTION_NAMES[a] for a in t.solver.optimal_actions(t.state)}
    bad = [n for n in ("Up", "Down", "Left", "Right") if n not in opt]
    good = sorted(opt)[0]
    assert candidate_correct(t, f"{good}</answer>")
    if bad:
        assert not candidate_correct(t, f"{bad[0]}</answer>")
    assert not candidate_correct(t, "blah")
    assert t.turn == 0 and not t.history


def test_episode_compute_matches_c_compute_and_realized():
    turns = [{"depth": 2, "generated_tokens": 4, "prompt_tokens": 100, "flops_gen": 1.0},
             {"depth": 4, "generated_tokens": 2, "prompt_tokens": 120, "flops_gen": 2.0, "flops_ctrl": 0.5}]
    out = episode_compute(turns)
    assert out["C_compute"] == pytest.approx(c_compute([2, 4], [4, 2]))
    assert out["flops_total"] == 3.5 and out["tokens_prefill"] == 220
    g = episode_compute([{"depth": 4, "generated_tokens": 3, "prompt_tokens": 1, "flops_gen": 0,
                          "realized_loops": [1, 2, 3]}])
    assert g["C_compute"] == pytest.approx(6 / 12)
    assert episode_compute([{"depth": 1, "generated_tokens": 4, "prompt_tokens": 1, "flops_gen": 0}])["C_compute"] == 0.25
    assert controller_flops(10) == 2 * OURO_P_BLOCK * 10
