"""Probe (unmodified OuroEngine): stopper w/ prefill; exit step chosen under threshold=1.0."""
import sys, json, torch
sys.path.insert(0, ".")
from alc.nestful.stopping import _top_level_array_complete
# Generated suffix after the '[' prefill never contains the opening bracket:
print("stopper on suffix w/o nested list:", _top_level_array_complete('{"name": "a", "arguments": {}, "label": "$var_1"}]'))
print("stopper on suffix w/ nested list :", _top_level_array_complete('{"name": "a", "arguments": {"x": [1, 2]}, "label": "$var_1"}]'))
from alc.ouro.inference import OuroEngine, GenerationConfig
from alc.sokoban.rollout import build_messages, make_env, SIMPLE_SOKOBAN_INSTRUCTION
eng = OuroEngine(model_id="/backup/users/achowd10/models/base/Ouro-1.4B", depth=4, device="cuda:0")
print("CausalLM.early_exit_threshold attr:", eng.model.early_exit_threshold, "early_exit_step:", eng.model.early_exit_step)
exits = []
def hook(mod, args, out):
    _, hs, gates = out
    rem = torch.ones_like(gates[0].squeeze(-1)); pdf = []
    for i, g in enumerate(gates):
        lam = torch.sigmoid(g.squeeze(-1))
        if i < len(gates) - 1: pdf.append(lam * rem); rem = rem * (1 - lam)
        else: pdf.append(rem)
    pdf = torch.stack(pdf, 2); cum = torch.cumsum(pdf, 2); mask = cum >= 1.0
    st = torch.argmax(mask.float(), 2); st[~mask.any(2)] = len(gates) - 1
    exits.extend(st[0, -1:].tolist())  # position whose logits are used
h = eng.model.model.register_forward_hook(hook)
env = make_env(); obs = env.reset(seed=15)
msgs = build_messages(SIMPLE_SOKOBAN_INSTRUCTION, obs, [], enable_think=False, actions_left=10)
for d in (1, 2, 3, 4):
    eng.set_depth(d); exits.clear()
    r = eng.generate(eng.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer>", GenerationConfig(max_new_tokens=16))
    print(f"d={d} exit steps used (0-idx):", sorted(set(exits)), "n_forwards", len(exits), repr(r.text))
h.remove()
print("OURO chat template:\n", eng.tokenizer.apply_chat_template([{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"assistant","content":"A"},{"role":"user","content":"U2"}], tokenize=False, add_generation_prompt=True))
print("eos", eng.tokenizer.eos_token, eng.tokenizer.eos_token_id, "pad", eng.tokenizer.pad_token)
from transformers import AutoTokenizer
qt = AutoTokenizer.from_pretrained("/backup/users/achowd10/models/base/Qwen3-1.7B-Base")
print("QWEN chat template:\n", qt.apply_chat_template([{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"assistant","content":"A"},{"role":"user","content":"U2"}], tokenize=False, add_generation_prompt=True))
print("qwen eos", qt.eos_token, qt.eos_token_id, "pad", qt.pad_token)
