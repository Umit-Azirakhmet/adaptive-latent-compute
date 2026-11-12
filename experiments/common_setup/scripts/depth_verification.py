#!/usr/bin/env python3
"""c0_depth_verification: layer forwards + latency vs configured depth (Ouro), Qwen latency reference.

Uses the existing hooks (OuroEngine.count_recurrent_passes) on a fixed 16-token generation from
a real Sokoban val prompt, plus R timed repeats per depth. Run on an otherwise idle GPU.

    python experiments/common_setup/scripts/depth_verification.py
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.interfaces.policy import GenerationConfig  # noqa: E402
from alc.models import load_policy  # noqa: E402
from alc.sokoban.env import SokobanTask  # noqa: E402
from alc.splits import sokoban_seeds  # noqa: E402

R, N_TOK = 10, 16


def timed(eng, ctx, depth=None):
    gen = GenerationConfig(max_new_tokens=N_TOK, stop_on_turn_end=False)
    eng._extra_generate_kwargs = {"min_new_tokens": N_TOK}
    try:
        eng.generate(ctx, gen, depth=depth)  # warmup
        rs = [eng.generate(ctx, gen, depth=depth) for _ in range(R)]
    finally:
        eng._extra_generate_kwargs = {}
    lat = [r.latency_s for r in rs]
    return {"latency_mean_s": statistics.mean(lat), "latency_std_s": statistics.stdev(lat),
            "prompt_tokens": rs[0].prompt_tokens, "generated_tokens": rs[0].generated_tokens,
            "flops_estimate": rs[0].compute["flops_estimate"]}


def main():
    env = SokobanTask()
    env.reset(sokoban_seeds("val", "easy")[0], "easy")
    ctx = env.context()
    out = {"n_repeats": R, "generated_tokens": N_TOK, "rows": []}
    eng = load_policy("ouro_base", depth=1)
    prompt_text, _ = eng.render_prompt(ctx)
    for d in (1, 2, 3, 4):
        eng.set_depth(d)
        c = eng.count_recurrent_passes(prompt_text, max_new_tokens=N_TOK)
        row = {"model": "ouro_base", "depth": d, "observed_ut_ids": c["observed_ut_ids"],
               "layer_forward_calls": c["layer_forward_calls"], "layer_calls_exact": c["layer_calls_exact"],
               **timed(eng, ctx)}
        out["rows"].append(row)
        print(row, flush=True)
    out["gpu"] = eng.gpu
    del eng
    import torch
    torch.cuda.empty_cache()
    q = load_policy("qwen_base")
    out["qwen"] = {"model": "qwen_base", **timed(q, ctx)}
    print(out["qwen"])
    p = ROOT / "experiments/common_setup/results/depth_verification.json"
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p)


if __name__ == "__main__":
    main()
