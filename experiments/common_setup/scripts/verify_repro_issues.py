"""Reproduce review issues (b) (c) (e) on the UNMODIFIED code (CPU only)."""
import json, threading, sys
sys.path.insert(0, ".")
from alc.nestful.stopping import _top_level_array_complete
from alc.ouro.flops import estimate_ouro_flops
from alc.ouro.inference import GenerationConfig
from alc.nestful.official_eval import DEFAULT_OFFICIAL_GEN, load_nestful_samples
from alc.nestful.executor import execute_one_call

print("(a) flops d=1:", estimate_ouro_flops(1, 100, 10), " d=4:", estimate_ouro_flops(4, 100, 10),
      " -> d=4 == 2*1.4e9*110 (one pass) =", 2*1.4e9*110)
print("(b) closed array, no trailing   :", _top_level_array_complete('[{"name":"a"}]'))
print("(b) closed array + trailing text:", _top_level_array_complete('[{"name":"a"}]\nuser: hi'))
# (c) replicate the merge loop in run_official_inference
base = dict(DEFAULT_OFFICIAL_GEN)
user = GenerationConfig(max_new_tokens=100)  # caller only wants to change max_new_tokens
for k, v in user.__dict__.items():
    base[k] = v
print("(c) stop_on_complete_json_array default=True, after override:", base["stop_on_complete_json_array"])
# (e) SIGALRM in a worker thread
s = [x for x in load_nestful_samples(limit=50) if x.gold_output][0]
call = s.gold_output[0]
main_res = execute_one_call(call, s.tools, {})
out = {}
t = threading.Thread(target=lambda: out.setdefault("r", execute_one_call(call, s.tools, {})))
t.start(); t.join()
print("(e) main thread  :", main_res[0], main_res[2])
print("(e) worker thread:", out["r"][0], out["r"][2])
