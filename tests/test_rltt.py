"""RLTT loss (alc/rl/losses/rltt.py, RQ2.2 §3.2) on a tiny real Ouro model (CPU)."""

from __future__ import annotations

import pytest
import torch

from alc.interfaces.policy import Context
from alc.interfaces.trainer import Episode, RolloutBatch, TurnSample
from alc.rl.losses import get_loss
from alc.rl.losses.rltt import loop_weights
from alc.rl.scoring import adapter_disabled, score_all, score_sequences
from tiny_models import tiny_ouro_engine

D = 4
EPISODES = [([5, 6, 7, 8], [[9, 10], [11]]), ([3, 4], [[12, 13, 14]])]
ADVS = [1.0, -0.5]
N_TOK = 6


def _episodes():
    return [Episode("e", [TurnSample(context=Context(text="x"), action_ids=a, action_text="", prompt_ids=p)
                          for a in acts]) for p, acts in EPISODES]


def _with_ref(eng, eps):
    turns = [t for e in eps for t in e.turns]
    with adapter_disabled(eng):
        refs = score_all(eng, [(t.prompt_ids, t.action_ids) for t in turns], max_tokens=4096, max_seqs=8, depth=D)
    for t, r in zip(turns, refs):
        t.ref_logprobs = r
    return eps


def _run(eng, loss_fn, eps, advs=ADVS):
    eng.model.zero_grad(set_to_none=True)
    loss, m = loss_fn(eng, RolloutBatch(eps, advantages=list(advs), meta={"token_normalizer": N_TOK}))
    loss.backward()
    grads = {n: p.grad.clone() for n, p in eng.model.named_parameters() if p.requires_grad}
    return loss.detach(), grads, m


@pytest.fixture(scope="module")
def eng():
    return tiny_ouro_engine(depth=D)


def test_loop_weights():
    assert loop_weights("uniform", 4) == [0.25] * 4
    assert loop_weights("linear", 4) == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert loop_weights([0, 0, 0, 2], 4) == [0, 0, 0, 1.0]
    assert loop_weights("exit_pdf", 4) is None
    for bad in ("nope", [1, 1], [-1, 1, 1, 1], [0, 0, 0, 0]):
        with pytest.raises(ValueError):
            loop_weights(bad, 4)
    with pytest.raises(ValueError):
        get_loss("rltt", depth=None)  # dense model


def test_per_loop_scores_last_row_is_grpo_logprob(eng):
    seqs = [(p, a) for p, acts in EPISODES for a in acts]
    pl = score_sequences(eng, seqs, depth=D, per_loop=True, need_entropy=True, need_exit_pdf=True)
    fl = score_sequences(eng, seqs, depth=D, need_entropy=True)
    for s, f, (_, a) in zip(pl, fl, seqs):
        assert s.logprobs.shape == (D, len(a)) and s.entropy_per_loop.shape == (D, len(a))
        assert torch.equal(s.logprobs[-1], f.logprobs) and torch.equal(s.entropy, f.entropy)
        assert torch.equal(s.entropy_per_loop[-1], f.entropy)
        assert s.exit_pdf.shape == (D, len(a)) and not s.exit_pdf.requires_grad
        assert torch.allclose(s.exit_pdf.sum(0), torch.ones(len(a)), atol=1e-6)
        assert not torch.allclose(s.logprobs[0], s.logprobs[-1])  # loops really differ


@pytest.mark.parametrize("kl_beta", [0.0, 0.02])
def test_rltt_with_final_loop_weight_equals_grpo_exactly(eng, kl_beta):
    eps = _with_ref(eng, _episodes())
    g_loss, g_grads, g_m = _run(eng, get_loss("grpo", kl_beta=kl_beta, depth=D), eps)
    r_loss, r_grads, r_m = _run(eng, get_loss("rltt", kl_beta=kl_beta, depth=D, weights=[0, 0, 0, 1]), eps)
    assert torch.equal(g_loss, r_loss)
    assert g_grads.keys() == r_grads.keys() and g_grads
    for k in g_grads:
        assert torch.equal(g_grads[k], r_grads[k]), k
    for key in ("pg_loss_sum", "kl_sum", "entropy_sum", "ratio_sum", "logp_sum", "clip_sum", "n_tokens"):
        assert r_m[key] == pytest.approx(g_m[key], abs=1e-9), key
    if kl_beta:
        assert g_m["kl_sum"] > 0  # the LoRA is random, so policy != reference


def test_gradient_reaches_lora_from_every_loop_and_combines_linearly(eng):
    eps = _episodes()
    one_hot = []
    for k in range(D):
        w = [0.0] * D
        w[k] = 1.0
        _, g, _ = _run(eng, get_loss("rltt", kl_beta=0.0, depth=D, weights=w), eps)
        norm = torch.sqrt(sum((v.float() ** 2).sum() for v in g.values()))
        assert norm > 0, f"loop {k + 1} sends no gradient"
        assert any(torch.count_nonzero(v) for n, v in g.items() if "lora_A" in n)
        assert any(torch.count_nonzero(v) for n, v in g.items() if "lora_B" in n)
        one_hot.append(g)
    for a in range(D):  # each loop's signal is distinct
        for b in range(a + 1, D):
            assert any(not torch.allclose(one_hot[a][n], one_hot[b][n]) for n in one_hot[a])
    for kind in ("uniform", "linear"):
        w = loop_weights(kind, D)
        _, g, m = _run(eng, get_loss("rltt", kl_beta=0.0, depth=D, weights=kind), eps)
        for n in g:
            assert torch.allclose(g[n], sum(wk * one_hot[k][n] for k, wk in enumerate(w)), atol=1e-6), (kind, n)
        assert m["weight_loop1_sum"] / m["n_tokens"] == pytest.approx(w[0])


def test_on_policy_gradient_equals_paper_reinforce(eng):
    """With old = detached current (ratio 1, clip inactive) the RLTT gradient is the paper's
    −Σ_j A_j Σ_k w_k ∇ log π_k(a_j) / N (Eq. 4/6)."""
    eps = _episodes()
    w = loop_weights("linear", D)
    _, g, _ = _run(eng, get_loss("rltt", kl_beta=0.0, depth=D, weights="linear"), eps)
    eng.model.zero_grad(set_to_none=True)
    tot = 0.0
    for e, a in zip(eps, ADVS):
        for t in e.turns:
            lp = score_sequences(eng, [(t.prompt_ids, t.action_ids)], depth=D, per_loop=True, grad=True)[0].logprobs
            tot = tot - a * sum(w[k] * lp[k].sum() for k in range(D)) / N_TOK
    tot.backward()
    for n, p in eng.model.named_parameters():
        if p.requires_grad:
            assert torch.allclose(p.grad, g[n], atol=1e-6), n


def test_kl_uses_only_the_final_loop(eng):
    eps = _with_ref(eng, _episodes())
    zero = [0.0, 0.0]  # A = 0: only the KL term has a gradient
    _, g_grpo, m_grpo = _run(eng, get_loss("grpo", kl_beta=0.5, depth=D), eps, zero)
    for kind in ("uniform", "linear", [1, 0, 0, 0]):
        _, g, m = _run(eng, get_loss("rltt", kl_beta=0.5, depth=D, weights=kind), eps, zero)
        assert m["kl_sum"] == pytest.approx(m_grpo["kl_sum"], rel=1e-6)
        for n in g:
            assert torch.allclose(g[n], g_grpo[n], atol=1e-7), (kind, n)
    # and the KL value is the k3 estimate on loop D's log-probs
    from alc.rl.losses.base import kl_penalty

    turns = [t for e in eps for t in e.turns]
    want = 0.0
    for t in turns:
        lp = score_sequences(eng, [(t.prompt_ids, t.action_ids)], depth=D, per_loop=True)[0].logprobs
        want += float(kl_penalty(lp[-1], t.ref_logprobs).sum())
    assert m_grpo["kl_sum"] == pytest.approx(want, rel=1e-5)


def test_per_loop_metrics_and_exit_pdf_weights(eng):
    eps = _episodes()
    _, g, m = _run(eng, get_loss("rltt", kl_beta=0.0, depth=D, weights="exit_pdf"), eps)
    assert any(torch.count_nonzero(v) for v in g.values())
    wsum = sum(m[f"weight_loop{k}_sum"] for k in range(1, D + 1))
    assert wsum == pytest.approx(m["n_tokens"], rel=1e-5)  # Σ_k w_k = 1 per token
    for k in range(1, D + 1):
        for key in ("pg_loss", "logp", "entropy", "clip", "weight"):
            assert f"{key}_loop{k}_sum" in m
        assert m[f"entropy_loop{k}_sum"] > 0
    assert m["logp_sum"] == pytest.approx(m[f"logp_loop{D}_sum"])
    # the exit gate itself is frozen (no trainable parameter in it)
    assert not any(p.requires_grad for n, p in eng.model.named_parameters() if "early_exit_gate" in n)


def test_exit_pdf_matches_ouro_formula():
    from alc.ouro.inference import exit_pdf_from_gates

    torch.manual_seed(0)
    gates = [torch.randn(3, 5, 1) for _ in range(4)]
    pdf = exit_pdf_from_gates(gates)
    lam = [torch.sigmoid(g.squeeze(-1)) for g in gates]
    want = torch.stack([lam[0], (1 - lam[0]) * lam[1], (1 - lam[0]) * (1 - lam[1]) * lam[2],
                        (1 - lam[0]) * (1 - lam[1]) * (1 - lam[2])], -1)
    assert torch.allclose(pdf, want, atol=1e-6) and torch.allclose(pdf.sum(-1), torch.ones(3, 5), atol=1e-6)


def test_trainer_stores_per_loop_old_logprobs_for_multi_update(eng):
    from alc.rl.config import GRPOConfig
    from alc.rl.trainer import GRPOTrainer

    tr = object.__new__(GRPOTrainer)
    tr.policy, tr.depth = eng, D
    tr.cfg = GRPOConfig(ppo_epochs=2, kl_beta=0.02)
    tr.loss_fn = get_loss("rltt", depth=D)
    turns = [t for e in _episodes() for t in e.turns]
    tr._score_reference_and_old(turns)
    for t in turns:
        assert t.old_logprobs_per_loop.shape == (D, len(t.action_ids))
        assert torch.equal(t.old_logprobs, t.old_logprobs_per_loop[-1])
        assert t.ref_logprobs.shape == (len(t.action_ids),)
    # ratio 1 at the stored olds -> same loss as on-policy
    l_old, _, m = _run(eng, tr.loss_fn, [Episode("e", [t]) for t in turns], [1.0] * len(turns))
    assert m["abs_ratio_dev_max"] < 1e-5


def test_rq22_configs_use_the_agreed_weights_and_only_differ_in_the_loss():
    from alc.rl.config import load_config

    d = "experiments/rq2_2_ouro_grpo_rltt/configs/"
    kinds = {"rltt_sokoban": "exit_pdf", "rltt_nestful": "exit_pdf", "rltt_uniform_sokoban": "uniform",
             "rltt_linear_w_sokoban": "linear"}
    ids = set()
    for name, kind in kinds.items():
        cfg = load_config(f"{d}{name}.yaml")
        assert cfg.loss == "rltt" and cfg.loss_kwargs == {"weights": kind}
        ids.add(cfg.run_id)
        a, b = cfg.to_dict(), load_config(f"{d}grpo_{cfg.env}.yaml").to_dict()
        assert {k for k in a if a[k] != b[k]} <= {"loss", "loss_kwargs", "run_id", "notes"}, name
    assert len(ids) == 4
