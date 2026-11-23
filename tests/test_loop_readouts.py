"""Per-loop val readouts (alc/rl/loop_readouts.py, RQ2.2 §7) on a tiny real Ouro (CPU)."""

from __future__ import annotations

import pytest
import torch

from alc.interfaces.policy import Context
from alc.interfaces.trainer import Episode, TurnSample
from alc.rl.loop_readouts import loop_readouts, sokoban_action_correct
from alc.rl.scoring import score_sequences
from tiny_models import tiny_ouro_engine

D = 4
NAMES = {i: ("Up", "Down", "Left", "Right")[i % 4] for i in range(2, 64)}  # 0 pad, 1 eos -> "junk"


class _DecTok:
    pad_token_id = 0
    eos_token_id = 1

    def decode(self, ids, skip_special_tokens=True):
        return NAMES.get(int(ids[0]), "junk") + "</answer>"


def _greedy(eng, prompt, n, loop=D - 1):
    """Teacher-forced greedy continuation under one loop's readout."""
    a = []
    for _ in range(n):
        ids = torch.tensor([prompt + a])
        with torch.no_grad(), eng._depth_scope(D) as used:
            h = eng._final_hidden(ids, torch.ones_like(ids), used, True)[loop][0, -1]
        a.append(int(eng._lm_head()(h).argmax()))
    return a


def _turn(prompt, action, info=None, text=""):
    return TurnSample(context=Context(text="x"), action_ids=action, action_text=text, prompt_ids=prompt,
                      info=info or {})


def test_sokoban_action_correct():
    info = {"optimal_actions": ["Up", "Left"]}
    assert sokoban_action_correct("Up</answer>", info) is True
    assert sokoban_action_correct("Down</answer>", info) is False
    assert sokoban_action_correct("junk", info) is False
    assert sokoban_action_correct("Up", {}) is None


def test_readouts_agreement_logp_and_hdelta():
    eng = tiny_ouro_engine(depth=D)
    prompts = [[5, 6, 7], [3, 4, 8, 2, 9]]
    turns = [_turn(p, _greedy(eng, p, 3), {"correct": True}) for p in prompts]
    turns.append(_turn([20, 21], [30, 31], {"correct": False}))  # arbitrary (non-greedy) action
    out = loop_readouts(eng, [Episode("e", turns)], depth=D, env="nestful", max_tokens=64, max_seqs=2)
    assert out["loop/turns"] == 3 and out["loop/tokens"] == 8
    assert out[f"loop/agree_loop{D}"] >= 2 / 3  # the greedy turns agree with the final loop by construction
    assert out[f"loop/acc_lb_loop{D}"] == pytest.approx(2 / 3)
    assert "loop/acc_loop1" not in out  # NESTful: no per-loop action checker
    # logp_loop{k} = per-token mean of score_sequences(per_loop) rows
    sc = score_sequences(eng, [(t.prompt_ids, t.action_ids) for t in turns], depth=D, per_loop=True)
    for k in range(D):
        want = sum(float(s.logprobs[k].sum()) for s in sc) / 8
        assert out[f"loop/logp_loop{k + 1}"] == pytest.approx(want, rel=1e-5)
    # hdelta from the raw loop states
    t = turns[0]
    ids = torch.tensor([t.prompt_ids + t.action_ids])
    with torch.no_grad():
        hs = eng._final_hidden(ids, torch.ones_like(ids), D, True)
    pos = [len(t.prompt_ids) + j - 1 for j in range(len(t.action_ids))]
    one = loop_readouts(eng, [Episode("e", [t])], depth=D, env="nestful", max_tokens=64, max_seqs=2)
    for k in range(D - 1):
        a, b = hs[k][0, pos].float(), hs[k + 1][0, pos].float()
        want = float(((b - a).norm(dim=-1) / a.norm(dim=-1)).mean())
        assert one[f"loop/hdelta_loop{k + 1}"] == pytest.approx(want, rel=1e-5)
    # micro-batching does not change the result
    big = loop_readouts(eng, [Episode("e", turns)], depth=D, env="nestful", max_tokens=4096, max_seqs=16)
    for k in out:
        if not k.endswith("readout_s"):
            assert big[k] == pytest.approx(out[k], rel=1e-5), k


def test_sokoban_per_loop_accuracy():
    eng = tiny_ouro_engine(depth=D)
    eng.tokenizer = _DecTok()
    p = [5, 6, 7]
    per_loop = [_greedy(eng, p, 1, loop=k)[0] for k in range(D)]
    a4 = per_loop[-1]
    name4 = NAMES.get(a4, "junk")
    names = [NAMES.get(a, "junk") for a in per_loop]
    assert len(set(per_loop)) > 1, "tiny model: loops should disagree for a meaningful test"
    # the taken action is loop 4's greedy token; mark exactly loop 4's decoded action as optimal
    info = {"optimal_actions": [name4], "correct": True}
    t = _turn(p, [a4], info, text=name4 + "</answer>")
    out = loop_readouts(eng, [Episode("e", [t])], depth=D, env="sokoban", max_tokens=64, max_seqs=4)
    for k in range(D):
        name_k = NAMES.get(per_loop[k], "junk")
        want = float(name_k in info["optimal_actions"])
        assert out[f"loop/acc_loop{k + 1}"] == want, (k, name_k, info)
        assert out[f"loop/agree_loop{k + 1}"] == float(per_loop[k] == a4)
