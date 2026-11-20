"""OuroEngine extensions on the real model (A100 smoke tests; skipped without CUDA)."""

import pytest
import torch

pytestmark = pytest.mark.gpu

SOKO_SEED = None


@pytest.fixture(scope="module")
def eng():
    from alc.ouro.inference import OuroEngine

    e = OuroEngine(depth=4)
    yield e
    del e
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def soko_ctx():
    from alc.sokoban.env import SokobanTask
    from alc.splits import sokoban_seeds

    env = SokobanTask()
    env.reset(sokoban_seeds("val", "easy")[0], "easy")
    return env, env.context()


def test_fixed_depth_realized_loops_and_flops(eng, soko_ctx):
    env, ctx = soko_ctx
    for d in (1, 4):
        r = eng.generate(ctx, env.gen_config(), depth=d)
        assert r.depth == d and r.realized_loops == [d] * r.generated_tokens
        assert r.compute["executed_depth"] == d
        assert r.compute["flops_estimate"] == eng.estimate_flops(r.prompt_tokens, r.generated_tokens, d)
    assert eng.depth == 4  # per-call depth restored


def test_flops_4x_from_loaded_weights(eng):
    block = eng.estimate_flops(300, 0, 4)
    assert block == 4 * eng.estimate_flops(300, 0, 1)
    assert eng.param_counts.block == 1_233_324_032 and eng.param_counts.head == 100_663_296


def test_gate_mode(eng, soko_ctx):
    env, ctx = soko_ctx
    eng.set_depth(4, exit_threshold=0.5)
    try:
        assert eng._causal().early_exit_threshold == 0.5
        r = eng.generate(ctx, env.gen_config())
        assert len(r.realized_loops) == r.generated_tokens
        assert all(1 <= k <= 4 for k in r.realized_loops)
        assert r.compute["executed_depth"] == 4
        assert r.compute["depth"] == pytest.approx(sum(r.realized_loops) / len(r.realized_loops))
        assert r.meta["exit_threshold"] == 0.5
        with pytest.raises(NotImplementedError):
            eng.logprobs(ctx, r.raw_ids)
    finally:
        eng.set_depth(4)
    assert eng._causal().early_exit_threshold == 1.0


def _hf_logprobs(eng, ctx, action_ids, exit_at_step):
    p = eng.encode_prompt(ctx)
    ids = torch.tensor([p + action_ids], device=eng.device)
    with torch.no_grad():
        # same (all-ones) mask as the engine: masked vs unmasked SDPA differ by bf16 noise only
        out = eng.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, exit_at_step=exit_at_step)
    lp = torch.log_softmax(out.logits[0].float(), -1)
    pos = torch.arange(len(p) - 1, len(p) + len(action_ids) - 1, device=eng.device)
    return lp[pos].gather(-1, ids[0, len(p):][:, None]).squeeze(-1)


def test_logprobs_match_hf_forward_per_loop(eng, soko_ctx):
    env, ctx = soko_ctx
    r = eng.generate(ctx, env.gen_config(), depth=4)
    res = eng.logprobs(ctx, r.raw_ids, depth=4, per_loop=True)
    assert res.per_loop.shape == (4, len(r.raw_ids))
    assert torch.allclose(res.per_loop[-1], res.token_logprobs)
    for k in range(4):
        ref = _hf_logprobs(eng, ctx, r.raw_ids, exit_at_step=k)
        assert torch.allclose(res.per_loop[k], ref, atol=1e-4), (k, res.per_loop[k], ref)
    # greedy tokens are the argmax at depth 4 -> log-prob is the max over the vocab (not tiny)
    assert res.token_logprobs.max() <= 0 and res.token_logprobs.min() > -5


def test_logprobs_batch_equals_single_and_text_action(soko_ctx):
    """Exact in fp32. (In bf16, padded batches use a different SDPA kernel and differ by
    up to ~0.3 nats on low-probability tokens — numerics, not a bug; see DECISIONS D12.)"""
    from alc.ouro.inference import OuroEngine

    env, ctx = soko_ctx
    ctx2 = env.context()
    ctx2.messages = ctx2.messages[:-1] + [{"role": "user", "content": ctx2.messages[-1]["content"] + "\n"}]
    acts = ["Up</answer>", "Left</answer>"]
    e32 = OuroEngine(depth=2, dtype=torch.float32)
    try:
        batch = e32.logprobs_batch([ctx, ctx2], acts)
        for c, a, b in zip([ctx, ctx2], acts, batch):
            s = e32.logprobs(c, a)
            assert s.action_ids == b.action_ids == e32.encode_action(a)
            assert torch.allclose(s.token_logprobs, b.token_logprobs, atol=1e-4)
    finally:
        del e32
        torch.cuda.empty_cache()


def test_logprobs_grad(eng, soko_ctx):
    _, ctx = soko_ctx
    w = eng._lm_head().weight
    w.requires_grad_(True)
    try:
        res = eng.logprobs(ctx, "Up</answer>", depth=1, grad=True)
        res.total.backward()
        assert w.grad is not None and torch.isfinite(w.grad).all()
    finally:
        w.grad = None
        w.requires_grad_(False)


def test_first_loop_state(eng, soko_ctx):
    _, ctx = soko_ctx
    h4 = eng.first_loop_state(ctx)
    eng.set_depth(1)
    h1 = eng.first_loop_state(ctx)
    eng.set_depth(4)
    assert h4.shape == (2048,) and h4.dtype == torch.float32 and torch.isfinite(h4).all()
    assert torch.allclose(h1, h4)
    assert eng.depth == 4 and eng._causal().config.total_ut_steps == 4


def test_set_depth_mid_episode_matches_fresh_engine(eng):
    """Depth switch between turns == fresh engine at that depth (KV cache sized per call)."""
    from alc.ouro.inference import OuroEngine
    from alc.sokoban.env import SokobanTask
    from alc.splits import sokoban_seeds

    env = SokobanTask()
    env.reset(sokoban_seeds("val", "easy")[1], "easy")
    eng.set_depth(2)
    r1 = eng.generate(env.context(), env.gen_config())
    env.step(r1.text)
    eng.set_depth(4)
    ctx_t2 = env.context()
    switched = eng.generate(ctx_t2, env.gen_config())
    eng.set_depth(1)
    eng.set_depth(4)  # bounce through d=1: cache must still be sized for 4 loops
    again = eng.generate(ctx_t2, env.gen_config())
    fresh = OuroEngine(depth=4)
    try:
        ref = fresh.generate(ctx_t2, env.gen_config())
        assert switched.raw_ids == ref.raw_ids == again.raw_ids
        assert switched.realized_loops == ref.realized_loops == [4] * ref.generated_tokens
        a = eng.logprobs(ctx_t2, ref.raw_ids)
        b = fresh.logprobs(ctx_t2, ref.raw_ids)
        assert torch.allclose(a.token_logprobs, b.token_logprobs, atol=1e-3)
    finally:
        del fresh
        torch.cuda.empty_cache()
