"""CPU tests for the GRPO trainer pieces (alc/rl). No real weights needed: a tiny random
Qwen3 stands in for the policy."""

import contextlib
import math

import pytest
import torch

from alc.interfaces.trainer import Episode, RolloutBatch, TurnSample
from alc.rl.advantages import group_advantages
from alc.rl.config import load_config
from alc.rl.curriculum import NestfulCurriculum, SokobanCurriculum
from alc.rl.generation import cut_action
from alc.rl.losses import get_loss
from alc.rl.losses.base import clipped_pg, kl_penalty
from alc.rl.metrics import is_echo_trap, max_repeat_run
from alc.rl.rewards import NestfulReward, SokobanReward
from alc.rl.scoring import adapter_disabled, micro_batches, score_sequences


def _turn(info, text="Up", ids=(1,)):
    from alc.interfaces.policy import Context

    return TurnSample(context=Context(text="x"), action_ids=list(ids), action_text=text, info=info)


# ------------------------------------------------------------------ rewards
def test_sokoban_reward_components():
    turns = [
        _turn({"valid": True, "boxes_on_target_before": 0, "boxes_on_target_after": 0}),
        _turn({"valid": False}),
        _turn({"valid": True, "boxes_on_target_before": 0, "boxes_on_target_after": 1}),
        _turn({"valid": True, "boxes_on_target_before": 1, "boxes_on_target_after": 0}),
        _turn({"valid": True, "boxes_on_target_before": 0, "boxes_on_target_after": 1, "success": True}),
    ]
    r, c = SokobanReward()(Episode("e", turns))
    assert c["solved"] == 1.0 and c["invalid"] == -0.1
    assert math.isclose(c["boxes"], 0.1) and math.isclose(c["moves"], -0.04)
    assert math.isclose(r, 1.0 + 0.1 - 0.04 - 0.1)


def test_nestful_reward_components():
    ok = {"status": "ok"}
    turns = [
        _turn({"kind": "final_answer", "feedback": {"status": "protocol_error"}}),
        _turn({"kind": "tool_call", "feedback": ok, "correct": True}),
        _turn({"kind": "tool_call", "feedback": {"status": "error"}, "correct": False}),
        _turn({"kind": "parse_error", "feedback": {"status": "parse_error"}}),
        _turn({"kind": "tool_call", "feedback": ok, "correct": True}),
        _turn({"kind": "final_answer", "feedback": {"status": "final"}, "success": True}),
    ]
    r, c = NestfulReward()(Episode("e", turns, meta={"n_gold": 4}))
    assert c["final"] == 1.0 and math.isclose(c["calls"], 0.1)
    assert math.isclose(c["errors"], -0.2) and c["protocol"] == -0.2
    # partial credit is capped at 0.2
    turns = [_turn({"kind": "tool_call", "feedback": ok, "correct": True})] * 5
    _, c = NestfulReward()(Episode("e", turns, meta={"n_gold": 2}))
    assert math.isclose(c["calls"], 0.2) and c["final"] == 0.0


# --------------------------------------------------------------- advantages
def test_group_advantages_and_zero_var_drop():
    r = [1, 0, 0, 1, 0.5, 0.5, 0.5, 0.5]
    g = ["a"] * 4 + ["b"] * 4
    adv, keep, st = group_advantages(r, g)
    assert keep == [True] * 4 + [False] * 4 and st["zero_var_frac"] == 0.5
    sd = torch.tensor([1.0, 0, 0, 1]).std().item()
    assert math.isclose(adv[0], 0.5 / (sd + 1e-6), rel_tol=1e-6) and adv[4] == 0.0
    assert math.isclose(sum(adv[:4]), 0.0, abs_tol=1e-9)


# ------------------------------------------------------------- curriculum
def test_curriculum_phases_and_determinism():
    c = SokobanCurriculum([{"until": 0.3, "mix": {"easy": 1.0}}, {"until": 1.0, "mix": {"easy": 0.5, "hard": 0.5}}],
                          total_steps=10, seed=0, seed_range=(0, 999), is_usable=lambda s, d: s % 3 == 0)
    assert {d for _, d in c.sample(0, 20)} == {"easy"}
    late = c.sample(9, 50)
    assert {d for _, d in late} == {"easy", "hard"} and all(s % 3 == 0 for s, _ in late)
    assert c.sample(5, 8) == c.sample(5, 8)
    n = NestfulCurriculum([{"until": 0.3, "mix": {"2": 1.0}}, {"until": 1.0, "mix": "natural"}], 10,
                          ids_by_bucket={"2": ["a", "b"], "3": ["c"], "4+": ["d"]})
    assert {b for _, b in n.sample(0, 20)} == {"2"}
    assert {b for _, b in n.sample(9, 200)} == {"2", "3", "4+"}


def test_echo_trap():
    assert max_repeat_run(list("aabbbbc")) == 4
    ep = Episode("e", [_turn({}, "Up")] * 4)
    assert is_echo_trap(ep) and not is_echo_trap(Episode("e", [_turn({}, "Up")] * 3))


# ------------------------------------------------------------- generation cut
class CharTok:
    """id = ord(char); 0 = eos/pad."""

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i != 0)


def test_cut_action_rules():
    tok = CharTok()
    enc = lambda s: [ord(c) for c in s]  # noqa: E731
    # stop token kept, padding after it dropped
    assert cut_action(enc("Up") + [0, 0, 0], tok, stop_ids=[0], pad_id=0) == enc("Up") + [0]
    # stop string: cut right after it completes, not at the padded end
    ids = enc("Left</answer>xyz")
    assert tok.decode(cut_action(ids, tok, stop_ids=[1], pad_id=2, stop_strings=["</answer>"])) == "Left</answer>"
    # json object closes; trailing tokens dropped
    ids = enc('{"a": {"b": 1}} trailing')
    assert tok.decode(cut_action(ids, tok, stop_ids=[1], pad_id=2, json_opener="{")) == '{"a": {"b": 1}}'


# ------------------------------------------------------------- tiny policy
class TinyEngine:
    """Minimal HFPolicyEngine stand-in around a random 2-layer Qwen3 (+ optional LoRA)."""

    family, supports_depth, d_max, device = "qwen", False, 1, "cpu"

    def __init__(self, lora=True):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=128)
        model = Qwen3ForCausalLM(cfg).float()
        if lora:
            from peft import LoraConfig, get_peft_model

            model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                                                     lora_dropout=0.0))
        self.model = model

        class _T:
            pad_token_id = 0

        self.tokenizer = _T()

    @contextlib.contextmanager
    def _depth_scope(self, depth):
        yield 1

    def _base(self):
        m = self.model
        while hasattr(m, "get_base_model") and m is not m.get_base_model():
            m = m.get_base_model()
        return m

    def _final_hidden(self, ids, mask, depth, per_loop):
        return [self._base().model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state]

    def _lm_head(self):
        return self._base().lm_head


def _manual_logprobs(eng, p, a):
    ids = torch.tensor([p + a])
    logits = eng._base()(input_ids=ids).logits[0].float()
    lp = torch.log_softmax(logits, -1)
    return torch.stack([lp[len(p) + i - 1, t] for i, t in enumerate(a)])


def test_scoring_matches_full_forward_and_padding_is_harmless():
    eng = TinyEngine(lora=False)
    seqs = [([5, 6, 7, 8], [9, 10]), ([11, 12], [13, 14, 15])]
    out = score_sequences(eng, seqs, need_entropy=True)
    for (p, a), s in zip(seqs, out):
        assert torch.allclose(s.logprobs, _manual_logprobs(eng, p, a), atol=1e-5)
        assert s.entropy.shape == (len(a),) and (s.entropy > 0).all()


def test_reference_equals_policy_at_init_and_kl_zero():
    eng = TinyEngine(lora=True)  # LoRA B = 0 -> policy == reference
    seqs = [([5, 6, 7], [8, 9])]
    pol = score_sequences(eng, seqs)[0].logprobs
    with adapter_disabled(eng):
        ref = score_sequences(eng, seqs)[0].logprobs
    assert torch.allclose(pol, ref, atol=1e-6)
    assert torch.allclose(kl_penalty(pol, ref), torch.zeros_like(pol), atol=1e-6)


def test_clipped_pg():
    logp = torch.log(torch.tensor([1.5, 0.5]))
    old = torch.zeros(2)
    loss, ratio, clipped = clipped_pg(logp, old, 1.0, 0.2)
    assert torch.allclose(loss, -torch.tensor([1.2, 0.5])) and clipped.tolist() == [True, False]
    loss, _, clipped = clipped_pg(logp, old, -1.0, 0.2)
    assert torch.allclose(loss, torch.tensor([1.5, 0.8])) and clipped.tolist() == [False, True]


def _episode(prompt, actions, adv_reward=0.0):
    from alc.interfaces.policy import Context

    turns = [TurnSample(context=Context(text="x"), action_ids=a, action_text="", prompt_ids=prompt) for a in actions]
    return Episode("e", turns, reward=adv_reward)


def test_grpo_loss_gradient_only_through_action_tokens_and_microbatch_invariance():
    eng = TinyEngine(lora=True)
    for n, p in eng.model.named_parameters():  # make LoRA non-trivial so grads flow to A and B
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.1)
    loss_fn = get_loss("grpo", clip_eps=0.2, kl_beta=0.0)
    e1, e2 = _episode([5, 6, 7, 8], [[9, 10], [11]]), _episode([3, 4], [[12, 13, 14]])
    n_tok = 6

    def grads(batches):
        eng.model.zero_grad()
        for b in batches:
            b.meta["token_normalizer"] = n_tok
            loss, m = loss_fn(eng, b)
            loss.backward()
        return {n: p.grad.clone() for n, p in eng.model.named_parameters() if p.requires_grad}

    full = grads([RolloutBatch([e1, e2], advantages=[1.0, -0.5])])
    split = grads([RolloutBatch([Episode("e", [t]) ], advantages=[a])
                   for e, a in ((e1, 1.0), (e2, -0.5)) for t in e.turns])
    for k in full:
        assert torch.allclose(full[k], split[k], atol=1e-6), k
    # zero advantage, no KL -> zero gradient
    z = grads([RolloutBatch([e1, e2], advantages=[0.0, 0.0])])
    assert all(torch.count_nonzero(v) == 0 for v in z.values())
    # on-policy: loss gradient == -A * grad(sum logp) / N
    eng.model.zero_grad()
    lp = score_sequences(eng, [([5, 6, 7, 8], [9, 10])], grad=True)[0].logprobs
    (-(lp.sum()) / n_tok).backward()
    ref = {n: p.grad.clone() for n, p in eng.model.named_parameters() if p.requires_grad}
    one = grads([RolloutBatch([_episode([5, 6, 7, 8], [[9, 10]])], advantages=[1.0])])
    for k in ref:
        assert torch.allclose(ref[k], one[k], atol=1e-6)
    # observation (prompt) tokens get no loss: changing the prompt only matters through conditioning,
    # and the number of scored positions equals the action length
    assert score_sequences(eng, [([5, 6, 7, 8], [9, 10])])[0].logprobs.numel() == 2


def test_micro_batches_partition():
    groups = micro_batches([10, 300, 50, 200, 120], max_tokens=400, max_seqs=3)
    assert sorted(i for g in groups for i in g) == list(range(5))


def test_configs_load_and_inherit():
    for name in ("pilot_sokoban_easy", "grpo_sokoban", "grpo_nestful"):
        cfg = load_config(f"experiments/rq2_1_qwen_grpo/configs/{name}.yaml")
        assert cfg.loss == "grpo" and cfg.clip_eps == 0.2 and cfg.lr == 1e-5 and cfg.run_id.startswith("rq21_")
    pilot = load_config("experiments/rq2_1_qwen_grpo/configs/pilot_sokoban_easy.yaml")
    assert pilot.steps == 50 and pilot.tasks_per_step == 8 and pilot.rollout_budget == 50 * 64
    with pytest.raises(ValueError):
        load_config("experiments/rq2_1_qwen_grpo/configs/grpo_sokoban.yaml", {"not_a_key": 1})
