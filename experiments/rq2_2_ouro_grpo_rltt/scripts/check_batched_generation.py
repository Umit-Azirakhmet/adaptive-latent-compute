#!/usr/bin/env python3
"""Validate batched (left-padded) Ouro generation against the sequential path (RQ2.2 item 5).

The RL policy is built exactly as for training (``build_rl_policy``: ouro_sft merged + fresh
RL LoRA, so step-0 policy == SFT). For each env:

1. greedy val episodes on the **sequential** path (``batched=False``, the current Ouro default)
   until ≥ ``--n-states`` turn states are collected (prompt ids + greedy action ids, timed);
2. the same states are generated again on the **batched** path (``batched=True``, the
   training chunking ``rollout_batch_size`` / ``rollout_batch_tokens``), greedy, timed;
3. token-for-token comparison of the action ids (+ prompt ids), and the first divergence.

Diagnostics for every mismatch: the top-1 / top-2 logit margin at the first diverging token (full
no-cache forward, unpadded) vs the typical margin, i.e. whether the sequential choice was a near-tie.
``--dtype float32`` repeats the whole comparison without bf16 rounding. Peak memory is recorded.

Optionally (``--episodes``) whole greedy val episodes are also run both ways and compared
(actions + success), which is what a val pass does in training.

    python experiments/rq2_2_ouro_grpo_rltt/scripts/check_batched_generation.py --env sokoban nestful --n-states 60
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from alc.rl.config import load_config  # noqa: E402
from alc.rl.generation import sample_actions  # noqa: E402
from alc.rl.rollout import EnvPool, collect_episodes, make_env_factory, rollout_gen_config  # noqa: E402
from alc.rl.trainer import val_instances  # noqa: E402

CONFIGS = ROOT / "experiments/rq2_2_ouro_grpo_rltt/configs"


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def token_margins(policy, prompt_ids, action_ids, depth) -> list:
    """Top-1 minus top-2 logit (final loop, full forward, no padding) at each action position."""
    ids = torch.tensor([list(prompt_ids) + list(action_ids)], device=policy.device)
    with policy._depth_scope(depth) as used:
        h = policy._final_hidden(ids, torch.ones_like(ids), used, False)[-1][0]
    lo = policy._lm_head()(h[len(prompt_ids) - 1: len(prompt_ids) - 1 + len(action_ids)]).float()
    top = lo.topk(2, -1).values
    return (top[:, 0] - top[:, 1]).tolist()


def check_env(policy, env: str, n_states: int, n_per_diff: int, episodes: bool, batch_size=None,
              batch_tokens=None, load_states=None) -> dict:
    cfg = load_config(CONFIGS / f"grpo_{env}.yaml")
    factory = make_env_factory(env)
    insts = val_instances(env, {**cfg.val, "n_per_difficulty": n_per_diff})
    # interleave difficulties so a prefix covers all of them
    by = {}
    for i in insts:
        by.setdefault(i[1], []).append(i)
    order = [x for grp in zip(*by.values()) for x in grp]
    policy.model.eval()
    bs = batch_size or cfg.rollout_batch_size
    bt = batch_tokens or cfg.rollout_batch_tokens
    kw = dict(depth=cfg.depth, max_turns=cfg.max_turns, max_new_tokens=cfg.max_new_tokens,
              batch_size=bs, max_batch_tokens=bt)

    # 1) sequential greedy episodes -> states
    pool = EnvPool(factory)
    states, seq_eps, t_seq, n_used = list(load_states or []), [], 0.0, 0
    for inst in ([] if load_states else order):
        sync()
        t0 = time.perf_counter()
        eps = collect_episodes(policy, pool, [inst], greedy=True, batched=False, **kw)
        sync()
        t_seq += time.perf_counter() - t0
        n_used += 1
        seq_eps += eps
        for t in eps[0].turns:
            states.append({"ctx": t.context, "prompt_ids": list(t.prompt_ids), "action_ids": list(t.action_ids),
                           "text": t.action_text, "difficulty": inst[1], "instance": str(inst[0])})
        if len(states) >= n_states:
            break
    n_turns_seq = len(states)

    # 2) the same states, batched, greedy
    gen = rollout_gen_config(pool.get(1)[0], temperature=1.0, greedy=True, max_new_tokens=cfg.max_new_tokens)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sync()
    t0 = time.perf_counter()
    outs = sample_actions(policy, [s["ctx"] for s in states], gen, depth=cfg.depth, batch_size=bs, batched=True,
                          max_batch_tokens=bt)
    sync()
    t_bat = time.perf_counter() - t0
    mem_bat = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None
    # sequential timing on exactly the same states (per-state generate only, no env stepping)
    sync()
    t0 = time.perf_counter()
    outs_seq = sample_actions(policy, [s["ctx"] for s in states], gen, depth=cfg.depth, batched=False)
    sync()
    t_seq_states = time.perf_counter() - t0
    if load_states:  # states recorded by another run (e.g. bf16): the baseline is THIS run's sequential output
        for s, q in zip(states, outs_seq):
            s["action_ids_recorded"], s["action_ids"], s["text"] = s["action_ids"], list(q.action_ids), q.text

    mism = []
    n_prompt_mism = 0
    for s, o, q in zip(states, outs, outs_seq):
        if o.prompt_ids != s["prompt_ids"]:
            n_prompt_mism += 1
        if q.action_ids != s["action_ids"]:  # sequential must be deterministic w.r.t. itself
            mism.append({"kind": "seq_vs_seq", "instance": s["instance"], "a": s["action_ids"], "b": q.action_ids})
        if o.action_ids != s["action_ids"]:
            a, b = s["action_ids"], o.action_ids
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            mar = token_margins(policy, s["prompt_ids"], a, cfg.depth)
            mism.append({"kind": "batched_vs_seq", "instance": s["instance"], "difficulty": s["difficulty"],
                         "margin_at_first_diff": mar[first] if first < len(mar) else None,
                         "seq_ids": a, "batched_ids": b,
                         "prompt_tokens": len(s["prompt_ids"]), "first_diff_token": first,
                         "seq_text": s["text"], "batched_text": o.text})
    margins = [min(token_margins(policy, s["prompt_ids"], s["action_ids"], cfg.depth)) for s in states if s["action_ids"]]
    margins.sort()
    res = {
        "min_action_margin_quantiles_all_states": {q: margins[min(len(margins) - 1, int(q * len(margins)))]
                                                   for q in (0.0, 0.05, 0.25, 0.5)} if margins else None,
        "gpu_mem_peak_batched_gb": mem_bat,
        "states_loaded": bool(load_states),
        "seq_differs_from_recorded": (sum(s["action_ids"] != s["action_ids_recorded"] for s in states)
                                      if load_states else None),
        "env": env, "states": len(states), "episodes_for_states": n_used,
        "difficulties": sorted({s["difficulty"] for s in states}),
        "batch_size": bs, "rollout_batch_tokens": bt,
        "exact_match": sum(1 for s, o in zip(states, outs) if o.action_ids == s["action_ids"]),
        "prompt_id_mismatches": n_prompt_mism,
        "mismatches": mism[:50], "n_mismatches": len([m for m in mism if m["kind"] == "batched_vs_seq"]),
        "seq_self_mismatches": len([m for m in mism if m["kind"] == "seq_vs_seq"]),
        "time_sequential_s": t_seq_states, "time_batched_s": t_bat,
        "speedup": t_seq_states / t_bat if t_bat else None,
        "time_sequential_episodes_s": t_seq, "turns_sequential_episodes": n_turns_seq,
        "action_tokens_mean": sum(len(s["action_ids"]) for s in states) / max(1, len(states)),
        "prompt_tokens_mean": sum(len(s["prompt_ids"]) for s in states) / max(1, len(states)),
    }
    if episodes:  # whole greedy episodes both ways on the same instances
        inst_used = order[:n_used]
        sync()
        t0 = time.perf_counter()
        bat_eps = collect_episodes(policy, EnvPool(factory), inst_used, greedy=True, batched=True, **kw)
        sync()
        res["episodes_batched_s"] = time.perf_counter() - t0
        same = [[t.action_ids for t in a.turns] == [t.action_ids for t in b.turns] for a, b in zip(seq_eps, bat_eps)]
        res["episodes_compared"] = len(same)
        res["episodes_identical"] = sum(same)
        res["episodes_success_seq"] = sum(bool(e.success) for e in seq_eps)
        res["episodes_success_batched"] = sum(bool(e.success) for e in bat_eps)
    res["_states"] = states
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", nargs="+", default=["sokoban", "nestful"])
    ap.add_argument("--n-states", type=int, default=60)
    ap.add_argument("--n-per-difficulty", type=int, default=40, help="val instances available per difficulty")
    ap.add_argument("--episodes", action="store_true", help="also compare whole greedy episodes")
    ap.add_argument("--batch-size", type=int, default=None, help="override rollout_batch_size")
    ap.add_argument("--batch-tokens", type=int, default=None, help="override rollout_batch_tokens (memory)")
    ap.add_argument("--dtype", default=None, help="e.g. float32 (default: the config's bfloat16)")
    ap.add_argument("--save-states", default=None, help="pickle the compared states (per env)")
    ap.add_argument("--load-states", default=None, help="compare on states pickled by --save-states (own file only)")
    ap.add_argument("--policy", default=None, help="init policy (default: the config's ouro_sft)")
    ap.add_argument("--out", default=str(ROOT / "experiments/rq2_2_ouro_grpo_rltt/results/batched_generation_check.json"))
    args = ap.parse_args()

    from alc.rl.policy_setup import build_rl_policy

    over = {k: v for k, v in (("init_policy", args.policy), ("dtype", args.dtype)) if v}
    cfg = load_config(CONFIGS / f"grpo_{args.env[0]}.yaml", over)
    policy = build_rl_policy(cfg)
    out = {"policy": cfg.init_policy, "dtype": cfg.dtype, "depth": cfg.depth, "gpu": getattr(policy, "gpu", None),
           "torch": torch.__version__, "results": []}
    import pickle

    loaded = pickle.loads(Path(args.load_states).read_bytes()) if args.load_states else {}
    saved = {}
    for env in args.env:
        r = check_env(policy, env, args.n_states, args.n_per_difficulty, args.episodes, args.batch_size,
                      args.batch_tokens, loaded.get(env))
        saved[env] = r.pop("_states")
        if args.save_states:
            Path(args.save_states).write_bytes(pickle.dumps(saved))
        out["results"].append(r)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2, default=str))  # after every env
        print(json.dumps({k: v for k, v in r.items() if k != "mismatches"}, indent=1), flush=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
