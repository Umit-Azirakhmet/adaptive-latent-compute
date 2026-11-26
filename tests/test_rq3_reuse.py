"""RQ3 loop-1 reuse: same actions/logits as plain batched generation at depth d; features = loop-1 pooled."""
import numpy as np
import pytest
import torch

from alc.controller.features import loop1_features
from alc.controller.reuse import sample_actions_reuse
from alc.rl.generation import sample_actions
from alc.rl.rollout import rollout_gen_config


@pytest.fixture(scope="module")
def eng():
    from alc.controller.testing import tiny_ouro_engine_real_tok

    try:
        return tiny_ouro_engine_real_tok(depth=4, seed=3)
    except FileNotFoundError as e:
        pytest.skip(str(e))


def _ctxs(n=5):
    from alc.sokoban.env import SokobanTask

    t = SokobanTask(strict_seeds=False)
    out = []
    for k in range(n):
        t.reset(100000 + k, ("easy", "medium", "hard")[k % 3])
        if k % 2:
            t.step("Left</answer>")
        out.append(t.context())
    return out, rollout_gen_config(t, temperature=0.0, greedy=True)


@pytest.mark.parametrize("bs", [1, 8])
def test_reuse_matches_plain_generation_mixed_depths(eng, bs):
    ctxs, gen = _ctxs()
    want = [1, 2, 3, 4, 2]
    acts, f, d = sample_actions_reuse(eng, ctxs, gen, lambda feats, idx: np.array(
        [want[int(np.argmin([abs(len(x) - n) for x in [eng.encode_prompt(c) for c in ctxs]]))] for n in feats.prompt_tokens]),
        batch_size=bs)
    lens = [len(eng.encode_prompt(c)) for c in ctxs]
    assert len(set(lens)) == len(lens)  # distinct lengths: the chooser above maps back unambiguously
    assert d.tolist() == want
    for i, c in enumerate(ctxs):
        ref = sample_actions(eng, [c], gen, depth=want[i], batch_size=1)[0]
        assert acts[i].action_ids == ref.action_ids, (i, want[i])
        assert acts[i].depth == want[i] and acts[i].flops == pytest.approx(ref.flops)
    ref_f = loop1_features(eng, ctxs, batch_size=1)
    np.testing.assert_allclose(f.pooled, ref_f.pooled, rtol=1e-4, atol=1e-5)
    assert np.isnan(f.entropy).all()
    assert eng.depth == 4 and eng.exit_threshold == 1.0


def test_reuse_first_step_logits_match(eng):
    """Stronger than token equality on a random model: the first generated token's scores agree."""
    ctxs, gen = _ctxs(2)
    from alc.controller import reuse as R

    captured = {}
    orig = eng._causal().generate

    def spy(*a, **k):
        k.update(output_scores=True, return_dict_in_generate=True)
        o = orig(*a, **k)
        captured.setdefault("scores", []).append(o.scores[0].clone())
        return o.sequences

    eng._causal().generate = spy
    try:
        R.sample_actions_reuse(eng, ctxs[:1], gen, lambda f, idx: np.array([3]), batch_size=1)
    finally:
        del eng._causal().generate
    ids = torch.tensor([eng.encode_prompt(ctxs[0])])
    eng._apply(3, 1.0)
    try:
        ref = eng._causal()(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1]
    finally:
        eng._apply(4, 1.0)
    torch.testing.assert_close(captured["scores"][0][0].float(), ref.float(), rtol=1e-4, atol=1e-4)


def test_rollout_with_reuse_equals_separate_pass(eng):
    from alc.controller.policy import ControllerRule, DepthPolicyNet
    from alc.controller.rollout import collect_controlled_episodes
    from alc.rl.rollout import EnvPool, make_env_factory

    torch.manual_seed(0)
    net = DepthPolicyNet(hidden_size=32)
    with torch.no_grad():
        net.fc2.bias.copy_(torch.tensor([0.0, 0.3, 0.2, 0.1]))
    inst = [(100000, "easy"), (100001, "medium"), (100002, "easy")]
    kw = dict(max_turns=3, batch_size=4, store_features=True)
    a = collect_controlled_episodes(eng, EnvPool(make_env_factory("sokoban")), inst, rule=ControllerRule(net, "argmax"),
                                    reuse_loop1=True, **kw)
    b = collect_controlled_episodes(eng, EnvPool(make_env_factory("sokoban")), inst, rule=ControllerRule(net, "argmax"),
                                    reuse_loop1=False, **kw)
    for x, y in zip(a, b):
        assert [t.depth for t in x.turns] == [t.depth for t in y.turns]
        assert [t.action_text for t in x.turns] == [t.action_text for t in y.turns]
        assert x.meta["flops_ctrl"] == 0 and y.meta["flops_ctrl"] > 0
        assert x.meta["flops_gen"] == pytest.approx(y.meta["flops_gen"])
        assert all(t.meta["loop1_reused"] and "logp" in t.meta for t in x.turns)
        for t, u in zip(x.turns, y.turns):
            np.testing.assert_allclose(t.meta["x_pooled"], u.meta["x_pooled"], rtol=1e-4, atol=1e-5)
            assert t.meta["probs"] == pytest.approx(u.meta["probs"], abs=1e-4)


def test_uncertainty_rule_never_uses_reuse(eng):
    from alc.controller.baselines import UncertaintyRule
    from alc.controller.rollout import collect_controlled_episodes
    from alc.rl.rollout import EnvPool, make_env_factory

    eps = collect_controlled_episodes(eng, EnvPool(make_env_factory("sokoban")), [(100000, "easy")],
                                      rule=UncertaintyRule([1, 2, 3]), reuse_loop1=True, max_turns=1)
    t = eps[0].turns[0]
    assert not t.meta["loop1_reused"] and t.meta["flops_ctrl"] > 0 and np.isfinite(t.meta["entropy"])
