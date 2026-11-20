import pytest
import torch

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def qeng():
    from alc.qwen.inference import QwenEngine

    e = QwenEngine()
    yield e
    del e
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def ctx_env():
    from alc.sokoban.env import SokobanTask
    from alc.splits import sokoban_seeds

    env = SokobanTask()
    env.reset(sokoban_seeds("val", "easy")[0], "easy")
    return env


def test_interface_and_generate(qeng, ctx_env):
    from alc.interfaces.policy import PolicyEngine

    assert isinstance(qeng, PolicyEngine) and qeng.family == "qwen" and not qeng.supports_depth
    r1 = qeng.generate(ctx_env.context(), ctx_env.gen_config())
    r4 = qeng.generate(ctx_env.context(), ctx_env.gen_config(), depth=4)  # ignored
    assert r1.raw_ids == r4.raw_ids and r1.depth == r4.depth == 1
    assert r1.compute["c_compute_turn"] is None and r1.realized_loops is None
    assert r1.generated_tokens <= 16
    assert qeng.param_counts.block == 1_409_410_048 and qeng.param_counts.head == 311_164_928


def test_logprobs_match_hf(qeng, ctx_env):
    ctx = ctx_env.context()
    r = qeng.generate(ctx, ctx_env.gen_config())
    res = qeng.logprobs(ctx, r.raw_ids, depth=3)
    p = qeng.encode_prompt(ctx)
    ids = torch.tensor([p + r.raw_ids], device=qeng.device)
    with torch.no_grad():
        lg = qeng.model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0].float()
    pos = torch.arange(len(p) - 1, len(p) + len(r.raw_ids) - 1, device=qeng.device)
    ref = torch.log_softmax(lg, -1)[pos].gather(-1, ids[0, len(p):][:, None]).squeeze(-1)
    assert torch.allclose(res.token_logprobs, ref, atol=1e-4)
    with pytest.raises(NotImplementedError):
        qeng.logprobs(ctx, r.raw_ids, per_loop=True)
    with pytest.raises(NotImplementedError):
        qeng.first_loop_state(ctx)
