"""Per-loop gradient-norm probe (GRPOTrainer._grad_probe, RQ2.2 §7) on a tiny real Ouro (CPU)."""

from __future__ import annotations

import copy

import pytest
import torch

from alc.interfaces.policy import Context
from alc.interfaces.trainer import Episode, TurnSample
from alc.rl.config import GRPOConfig
from alc.rl.losses import get_loss
from alc.rl.policy_setup import trainable_parameters
from alc.rl.trainer import GRPOTrainer
from tiny_models import tiny_ouro_engine

D = 4


def _episodes():
    data = [([5, 6, 7, 8], [[9, 10], [11]]), ([3, 4], [[12, 13, 14]]), ([20, 21, 22], [[23]])]
    return [Episode("e", [TurnSample(context=Context(text="x"), action_ids=a, action_text="", prompt_ids=p)
                          for a in acts]) for p, acts in data]


def _trainer(eng, weights="uniform", probe_every=1, checkpointing=False):
    tr = object.__new__(GRPOTrainer)
    tr.policy, tr.depth, tr.step = eng, D, 0
    tr.cfg = GRPOConfig(kl_beta=0.0, grad_probe_every=probe_every, micro_batch_size=2, lr=1e-2, warmup_steps=0)
    tr.loss_fn = get_loss("rltt", kl_beta=0.0, depth=D, weights=weights)
    tr.params = trainable_parameters(eng)
    tr.opt = torch.optim.AdamW(tr.params, lr=tr.cfg.lr)
    if checkpointing:
        eng.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return tr


def _state(eng):
    return {n: p.detach().clone() for n, p in eng.model.named_parameters() if p.requires_grad}


@pytest.mark.parametrize("checkpointing", [False, True])
def test_probe_does_not_change_the_update_and_decomposes_the_gradient(checkpointing):
    advs = [1.0, -0.5, 0.25]
    after = {}
    outs = {}
    for every in (0, 1):
        eng = tiny_ouro_engine(depth=D)
        if checkpointing and not getattr(eng._causal(), "supports_gradient_checkpointing", False):
            pytest.skip("Ouro does not support gradient checkpointing")
        tr = _trainer(eng, probe_every=every, checkpointing=checkpointing)
        outs[every] = tr._update(_episodes(), advs)
        after[every] = _state(eng)
    for n in after[0]:
        assert torch.allclose(after[0][n], after[1][n], atol=1e-6), n
    o = outs[1]
    assert "gradnorm_loop1" not in outs[0]
    for k in range(1, D + 1):
        assert o[f"gradnorm_loop{k}"] > 0
        assert -1.0 <= o[f"gradcos_loop{k}"] <= 1.0 + 1e-6
    assert sum(o[f"gradfrac_loop{k}"] for k in range(1, D + 1)) == pytest.approx(1.0)
    assert o["probe_tokens"] > 0 and o["probe_s"] >= 0
    assert [o[f"weight_probe_loop{k}"] for k in range(1, D + 1)] == pytest.approx([0.25] * D)  # uniform weights here
    # triangle inequality: |Σ g_k| ≤ Σ |g_k|
    assert o["gradnorm_pg_probe"] <= sum(o[f"gradnorm_loop{k}"] for k in range(1, D + 1)) + 1e-6


def test_probe_matches_manual_per_loop_gradients():
    eng = tiny_ouro_engine(depth=D)
    tr = _trainer(eng, weights="linear")
    eps = _episodes()[:1]  # one micro-batch (2 turns <= micro_batch_size)
    n_tok = sum(len(t.action_ids) for t in eps[0].turns)
    want = []
    for k in range(D):
        w = [0.0] * D
        w[k] = [0.1, 0.2, 0.3, 0.4][k]  # loop k's linear weight alone
        f = get_loss("rltt", kl_beta=0.0, depth=D, weights=w)
        eng.model.zero_grad(set_to_none=True)
        from alc.interfaces.trainer import RolloutBatch

        loss, _ = f(eng, RolloutBatch([Episode("e", [t]) for t in eps[0].turns], advantages=[1.0, 1.0],
                                      meta={"token_normalizer": n_tok}))
        # explicit weights are renormalised to sum 1 -> undo by multiplying with the weight
        (loss * w[k]).backward()
        want.append(float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in tr.params if p.grad is not None))))
    out = tr._update(eps, [1.0])
    for k in range(D):
        assert out[f"gradnorm_loop{k + 1}"] == pytest.approx(want[k], rel=1e-4), k


def test_one_hot_final_loop_puts_all_gradient_on_loop_4_and_grpo_has_no_probe():
    eng = tiny_ouro_engine(depth=D)
    out = _trainer(eng, weights=[0, 0, 0, 1])._update(_episodes(), [1.0, -0.5, 0.25])
    assert out["gradnorm_loop1"] == out["gradnorm_loop2"] == out["gradnorm_loop3"] == 0.0
    assert out["gradfrac_loop4"] == pytest.approx(1.0) and out["gradcos_loop4"] == pytest.approx(1.0)
    tr = _trainer(tiny_ouro_engine(depth=D))
    tr.loss_fn = get_loss("grpo", kl_beta=0.0, depth=D)
    assert not tr._probe_due()
    assert "gradnorm_loop1" not in tr._update(_episodes(), [1.0, -0.5, 0.25])


def test_probe_samples_micro_batches_of_all_lengths():
    """Not always the shortest one (micro_batches sorts by length)."""
    seen = set()
    for step in range(0, 12):
        tr = _trainer(tiny_ouro_engine(depth=D), probe_every=1)
        tr.step = step
        seen.add(tr._update(_episodes(), [1.0, -0.5, 0.25])["probe_tokens"])
    assert len(seen) > 1


def test_probe_schedule():
    tr = _trainer(tiny_ouro_engine(depth=D), probe_every=5)
    due = []
    for s in range(12):
        tr.step = s
        due.append(tr._probe_due())
    assert [s for s, d in enumerate(due) if d] == [0, 5, 10]
