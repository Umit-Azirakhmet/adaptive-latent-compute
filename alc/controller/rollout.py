"""Episodes where each turn's depth comes from a depth rule (RQ3 spec §3), the exit gate, or the online oracle.

Mirrors :func:`alc.rl.rollout.collect_episodes` (same envs, prompts, cut rule, ``sample_actions``), with:

* **per-row depth**: each turn, live episodes are grouped by their chosen depth and each group is one
  ``sample_actions`` call (``collect_episodes`` takes a single depth per batch);
* **greedy backbone** decoding (DECISIONS R3): given the depths an episode is deterministic;
* the loop-1 feature pass (only for rules with ``needs_features``), whose FLOPs are charged per turn;
* ``gate=t``: depth 4 with exit threshold ``t``, realized loops per row (:mod:`alc.controller.gate_hook`);
* ``oracle=True``: each turn generate at d = 1..4, keep the smallest depth whose action the strict checker
  accepts (else 4). Not deployable; the search cost is logged as ``flops_search``, outside ``flops_total``.

Every turn's ``TurnSample.meta`` holds depth, tokens, FLOPs (gen / ctrl), realized loops, entropy, the
controller's log-prob/probs, and (``store_features``) the controller input for the REINFORCE update.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from alc.controller.baselines import DEPTHS, TurnBatch, candidate_correct
from alc.controller.compute import controller_flops, episode_compute
from alc.controller.features import loop1_features
from alc.controller.gate_hook import RealizedLoops
from alc.interfaces.trainer import Episode, TurnSample
from alc.rl.generation import SampledAction, sample_actions
from alc.rl.rollout import EnvPool, rollout_gen_config

Instance = Tuple[Union[int, str], str]


def _gate_actions(engine: Any, ctxs: Sequence[Any], gen: Any, threshold: float, batch_size: int,
                  max_batch_tokens: Optional[int]) -> List[Tuple[SampledAction, List[int]]]:
    """Depth-4 gate generation with per-row realized loops. One generate() per chunk so the hook's rows
    map to chunk rows; ``sample_actions`` sorts a chunk by prompt length (stable), and so do we."""
    lens = [len(engine.encode_prompt(c)) for c in ctxs]
    order = sorted(range(len(ctxs)), key=lambda i: lens[i])
    chunks: List[List[int]] = []
    for i in order:
        cur = chunks[-1] if chunks else None
        size = lens[i] + gen.max_new_tokens
        if cur is None or len(cur) >= batch_size or (max_batch_tokens and size * (len(cur) + 1) > max_batch_tokens):
            chunks.append([i])
        else:
            cur.append(i)
    out: List[Optional[Tuple[SampledAction, List[int]]]] = [None] * len(ctxs)
    for idx in chunks:
        sub = [ctxs[i] for i in idx]
        with RealizedLoops(engine, threshold) as rec:
            acts = sample_actions(engine, sub, gen, depth=4, batch_size=len(sub), batched=True, max_batch_tokens=None)
        sub_order = sorted(range(len(sub)), key=lambda r: lens[idx[r]])  # generate-row order inside the chunk
        rows = rec.per_row([acts[r].generated_tokens for r in sub_order])
        for k, r in enumerate(sub_order):
            out[idx[r]] = (acts[r], rows[k])
    return out  # type: ignore[return-value]


def collect_controlled_episodes(
    engine: Any, pool: EnvPool, instances: Sequence[Instance], *, rule: Any = None, gate: Optional[float] = None,
    oracle: bool = False, group_ids: Optional[Sequence[str]] = None, reward_fn: Any = None, lam: float = 0.0,
    batch_size: int = 64, max_batch_tokens: Optional[int] = 32768, feat_batch_size: int = 16,
    feat_max_batch_tokens: Optional[int] = 32768, max_turns: Optional[int] = None, role: int = 0,
    store_features: bool = False, reuse_loop1: bool = False,
) -> List[Episode]:
    """One full greedy episode per instance. Exactly one of ``rule`` / ``gate`` / ``oracle``.

    ``ep.reward`` = R_task − λ · C_compute when ``reward_fn`` is given (R_task in ``ep.meta``).
    ``reuse_loop1``: for rules with ``reuse_ok`` (the controller MLP), loop 1 of generation is the feature pass
    (:mod:`alc.controller.reuse`), so ``flops_ctrl`` = 0 (DECISIONS R14).
    """
    if sum([rule is not None, gate is not None, bool(oracle)]) != 1:
        raise ValueError("give exactly one of rule / gate / oracle")
    envs = pool.get(len(instances))
    eps: List[Episode] = []
    for j, ((seed, diff), env) in enumerate(zip(instances, envs)):
        env.reset(seed, diff)
        if max_turns:
            env.max_turns = min(env.max_turns, int(max_turns))
        meta: Dict[str, Any] = {"seed": seed, "difficulty": env.difficulty, "max_turns": env.max_turns,
                                "env": env.name}
        if hasattr(env, "sample"):
            meta["n_gold"] = len(env.sample.gold_output)
        if hasattr(env, "optimal_len"):
            meta["optimal_len"] = env.optimal_len
        eps.append(Episode(instance_id=env.instance_id, turns=[],
                           group_id=None if group_ids is None else str(group_ids[j]), meta=meta))
    if not envs:
        return eps
    gen = rollout_gen_config(envs[0], temperature=0.0, greedy=True)
    old_depth, old_thr = engine.depth, engine.exit_threshold
    if gate is not None:
        engine.set_depth(4, exit_threshold=float(gate))
    alive = list(range(len(instances)))
    t0 = time.perf_counter()
    try:
        while alive:
            ctxs = [envs[j].context() for j in alive]
            tidx = np.array([envs[j].turn for j in alive], np.int64)
            feats = None
            choice = None
            realized: List[Optional[List[int]]] = [None] * len(alive)
            search: List[float] = [0.0] * len(alive)
            none_flag: List[bool] = [False] * len(alive)
            outs: List[Optional[SampledAction]] = [None] * len(alive)
            if rule is not None and reuse_loop1 and getattr(rule, "reuse_ok", False):
                from alc.controller.baselines import DepthChoice
                from alc.controller.reuse import sample_actions_reuse

                n_a = len(alive)
                lp, pr = np.zeros(n_a, np.float32), np.zeros((n_a, 4), np.float32)

                def _choose(f, rows):
                    b = TurnBatch(features=f, turn_idx=tidx[rows], budget=np.ones(len(rows), np.float32),
                                  role=np.full(len(rows), role, np.int64),
                                  meta={"instance_id": [envs[alive[r]].instance_id for r in rows]})
                    ch = rule.choose(b)
                    if ch.logp is not None:
                        lp[rows] = ch.logp
                    if ch.probs is not None:
                        pr[rows] = ch.probs
                    return ch.depths

                acts, feats, depths = sample_actions_reuse(engine, ctxs, gen, _choose, batch_size=batch_size,
                                                           max_batch_tokens=max_batch_tokens)
                outs = list(acts)
                choice = DepthChoice(depths, logp=lp, probs=pr)
                reused = True
            elif rule is not None:
                reused = False
                if getattr(rule, "needs_features", False):
                    feats = loop1_features(engine, ctxs, batch_size=feat_batch_size,
                                           max_batch_tokens=feat_max_batch_tokens)
                batch = TurnBatch(features=feats, turn_idx=tidx, budget=np.ones(len(alive), np.float32),
                                  role=np.full(len(alive), role, np.int64),
                                  meta={"instance_id": [envs[j].instance_id for j in alive],
                                        "difficulty": [envs[j].difficulty for j in alive]})
                choice = rule.choose(batch)
                depths = np.asarray(choice.depths, np.int64)
                groups: Dict[int, List[int]] = defaultdict(list)
                for r, d in enumerate(depths.tolist()):
                    if d not in DEPTHS:
                        raise ValueError(f"rule {getattr(rule, 'name', rule)} chose depth {d}")
                    groups[d].append(r)
                for d, rows in sorted(groups.items()):
                    acts = sample_actions(engine, [ctxs[r] for r in rows], gen, depth=d, batch_size=batch_size,
                                          batched=True, max_batch_tokens=max_batch_tokens)
                    for r, a in zip(rows, acts):
                        outs[r] = a
            elif gate is not None:
                reused = False
                for r, (a, rl) in enumerate(_gate_actions(engine, ctxs, gen, float(gate), batch_size,
                                                          max_batch_tokens)):
                    outs[r], realized[r] = a, rl
                depths = np.full(len(alive), 4, np.int64)
            else:
                reused = False
                cand = {d: sample_actions(engine, ctxs, gen, depth=d, batch_size=batch_size, batched=True,
                                          max_batch_tokens=max_batch_tokens) for d in DEPTHS}
                depths = np.full(len(alive), 4, np.int64)
                for r, j in enumerate(alive):
                    ok = [d for d in DEPTHS if candidate_correct(envs[j], cand[d][r].text)]
                    depths[r] = ok[0] if ok else 4
                    none_flag[r] = not ok
                    outs[r] = cand[int(depths[r])][r]
                    search[r] = sum(cand[d][r].flops for d in DEPTHS)
            still = []
            for r, (j, ctx) in enumerate(zip(alive, ctxs)):
                o = outs[r]
                assert o is not None
                obs, rew, done, info = envs[j].step(o.text)
                m: Dict[str, Any] = {"turn_idx": int(tidx[r]), "depth": int(depths[r]),
                                     "prompt_tokens": o.prompt_tokens, "generated_tokens": o.generated_tokens,
                                     "flops_gen": float(o.flops), "latency_s": o.latency_s,
                                     "flops_ctrl": (float(controller_flops(o.prompt_tokens))
                                                    if feats is not None and not reused else 0.0),
                                     "loop1_reused": bool(reused),
                                     "realized_loops": realized[r], "flops_search": search[r]}
                if feats is not None:
                    if not reused:
                        m["entropy"], m["maxprob"] = float(feats.entropy[r]), float(feats.maxprob[r])
                    if store_features:
                        m["x_pooled"] = feats.pooled[r].copy()
                        m["x_budget"], m["x_role"] = 1.0, int(role)
                if choice is not None and choice.logp is not None:
                    m["logp"] = float(choice.logp[r])
                if choice is not None and choice.probs is not None:
                    m["probs"] = [float(x) for x in choice.probs[r]]
                if oracle:
                    m["oracle_none"] = none_flag[r]
                eps[j].turns.append(TurnSample(context=ctx, action_ids=o.action_ids, action_text=o.text,
                                               depth=int(depths[r]), reward=float(rew), info=info,
                                               prompt_ids=o.prompt_ids, meta=m))
                if done:
                    eps[j].success = bool(info.get("success"))
                else:
                    still.append(j)
            alive = still
    finally:
        engine.set_depth(old_depth, exit_threshold=old_thr)
    wall = time.perf_counter() - t0
    for ep in eps:
        ep.meta.update(episode_compute([t.meta for t in ep.turns]))
        ep.meta["rollout_wall_s"] = wall
        if reward_fn is not None:
            r_task, comps = reward_fn(ep)
            ep.meta["R_task"] = float(r_task)
            ep.reward_components = comps
            ep.reward = float(r_task) - float(lam) * float(ep.meta["C_compute"] or 0.0)
    return eps


def episode_record(ep: Episode, *, policy: str, step: Optional[int] = None, advantage: Optional[float] = None,
                   kept: Optional[bool] = None) -> Dict[str, Any]:
    """Compact JSON row (EpisodeRecord fields of 01 §9 + per-turn lists; no prompts, no tensors)."""
    keys = ("C_compute", "tokens_gen", "tokens_prefill", "mean_depth_token", "mean_depth_turn", "flops_gen",
            "flops_ctrl", "flops_total", "flops_search", "R_task", "difficulty", "seed", "env", "optimal_len",
            "n_gold", "max_turns")
    t = ep.turns
    return {"policy": policy, "step": step, "instance_id": ep.instance_id, "group_id": ep.group_id,
            "solved": bool(ep.success), "reward": ep.reward, "components": ep.reward_components,
            "advantage": advantage, "kept": kept, "turns": len(t), **{k: ep.meta.get(k) for k in keys},
            "depths_per_turn": [x.depth for x in t],
            "realized_mean_per_turn": [(sum(x.meta["realized_loops"]) / len(x.meta["realized_loops"]))
                                       if x.meta.get("realized_loops") else None for x in t],
            "gen_tokens_per_turn": [x.meta["generated_tokens"] for x in t],
            "prefill_tokens_per_turn": [x.meta["prompt_tokens"] for x in t],
            "turn_types": [x.info.get("turn_type") for x in t], "correct": [x.info.get("correct") for x in t],
            "valid": [bool(x.info.get("valid")) for x in t], "actions": [x.action_text for x in t],
            "entropy": [x.meta.get("entropy") for x in t], "probs": [x.meta.get("probs") for x in t],
            "invalid_turns": sum(1 for x in t if not x.info.get("valid"))}
