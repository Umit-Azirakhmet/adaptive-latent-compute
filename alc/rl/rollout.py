"""Multi-episode rollout collection: many env instances advance one turn at a time.

Each turn, the contexts of all live episodes are sampled together
(:func:`alc.rl.generation.sample_actions`), then every env steps on its own action.
Prompts are exactly the env's §4.2 prompts (``env.context()``), the same ones every
evaluation uses. Returns :class:`alc.interfaces.trainer.Episode` objects with one
:class:`TurnSample` per model turn (prompt ids + sampled action ids + env info).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from alc.interfaces.policy import GenerationConfig, merge_gen_config
from alc.interfaces.trainer import Episode, TurnSample
from alc.rl.generation import sample_actions

Instance = Tuple[Union[int, str], str]


class EnvPool:
    """Reusable env objects (RAGEN envs and NESTful gold replays are cached inside)."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        self.factory = factory
        self.envs: List[Any] = []

    def get(self, n: int) -> List[Any]:
        while len(self.envs) < n:
            self.envs.append(self.factory())
        return self.envs[:n]


def make_env_factory(env: str) -> Callable[[], Any]:
    if env == "sokoban":
        from alc.sokoban.env import SokobanTask

        return lambda: SokobanTask(strict_seeds=False)
    if env.startswith("nestful"):
        from alc.checker.nestful import NestfulChecker
        from alc.nestful.env import NestfulInteractiveTask
        from alc.splits import _all_nestful

        samples = _all_nestful()
        checker = NestfulChecker()  # shared: gold replays are cached once
        return lambda: NestfulInteractiveTask(samples, checker=checker)
    raise ValueError(f"unknown env {env!r}")


def rollout_gen_config(env: Any, *, temperature: float, top_p: float = 1.0, top_k: int = 0, greedy: bool = False,
                       max_new_tokens: Optional[int] = None) -> GenerationConfig:
    over: Dict[str, Any] = ({"do_sample": False, "temperature": 0.0} if greedy else
                            {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k,
                             "repetition_penalty": 1.0})
    if max_new_tokens:
        over["max_new_tokens"] = max_new_tokens
    return merge_gen_config(env.gen_config(), over)


def collect_episodes(engine: Any, pool: EnvPool, instances: Sequence[Instance], *, group_ids: Optional[Sequence[str]] = None,
                     reward_fn: Any = None, temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0,
                     greedy: bool = False, depth: Optional[int] = None, batch_size: int = 32, batched: bool = True,
                     max_turns: Optional[int] = None, max_new_tokens: Optional[int] = None,
                     max_batch_tokens: Optional[int] = None) -> List[Episode]:
    """Run one full episode per instance. ``group_ids[j]`` tags GRPO groups."""
    envs = pool.get(len(instances))
    eps: List[Episode] = []
    for j, ((seed, diff), env) in enumerate(zip(instances, envs)):
        env.reset(seed, diff)
        if max_turns:
            env.max_turns = min(env.max_turns, int(max_turns))
        meta: Dict[str, Any] = {"seed": seed, "difficulty": env.difficulty, "max_turns": env.max_turns,
                                "env": env.name, "tokens_prefill": 0, "tokens_gen": 0, "flops": 0.0, "latency_s": 0.0}
        if hasattr(env, "sample"):
            meta["n_gold"] = len(env.sample.gold_output)
        if hasattr(env, "optimal_len"):
            meta["optimal_len"] = env.optimal_len
        eps.append(Episode(instance_id=env.instance_id, turns=[], group_id=None if group_ids is None else str(group_ids[j]),
                           meta=meta))
    gen = rollout_gen_config(envs[0], temperature=temperature, top_p=top_p, top_k=top_k, greedy=greedy,
                             max_new_tokens=max_new_tokens) if envs else None
    alive = list(range(len(instances)))
    t0 = time.perf_counter()
    while alive:
        ctxs = [envs[j].context() for j in alive]
        outs = sample_actions(engine, ctxs, gen, depth=depth, batch_size=batch_size, batched=batched,
                              max_batch_tokens=max_batch_tokens)
        still = []
        for j, ctx, o in zip(alive, ctxs, outs):
            obs, r, done, info = envs[j].step(o.text)
            ep = eps[j]
            ep.turns.append(TurnSample(context=ctx, action_ids=o.action_ids, action_text=o.text, depth=o.depth,
                                       reward=float(r), info=info, prompt_ids=o.prompt_ids,
                                       meta={"prompt_tokens": o.prompt_tokens, "generated_tokens": o.generated_tokens,
                                             "flops": o.flops, "latency_s": o.latency_s}))
            ep.meta["tokens_prefill"] += o.prompt_tokens
            ep.meta["tokens_gen"] += o.generated_tokens
            ep.meta["flops"] += o.flops
            ep.meta["latency_s"] += o.latency_s
            if done:
                ep.success = bool(info.get("success"))
            else:
                still.append(j)
        alive = still
    wall = time.perf_counter() - t0
    for ep in eps:
        ep.meta["rollout_wall_s"] = wall
        # Empty actions can't be scored; they only happen if generation hit EOS at once.
        if reward_fn is not None:
            ep.reward, ep.reward_components = reward_fn(ep)
    return eps


def episode_to_json(ep: Episode, *, step: Optional[int] = None, advantage: Optional[float] = None,
                    kept: Optional[bool] = None) -> Dict[str, Any]:
    """Compact JSON view of an episode for rollouts.jsonl (no tensors, no full prompts)."""
    return {
        "step": step, "instance_id": ep.instance_id, "group_id": ep.group_id, "reward": ep.reward,
        "components": ep.reward_components, "success": ep.success, "advantage": advantage, "kept": kept,
        "difficulty": ep.meta.get("difficulty"), "seed": ep.meta.get("seed"), "turns": len(ep.turns),
        "actions": [t.action_text for t in ep.turns],
        "valid": [bool(t.info.get("valid")) for t in ep.turns],
        "correct": [t.info.get("correct") for t in ep.turns],
        "turn_types": [t.info.get("turn_type") for t in ep.turns],
        "tokens_gen": ep.meta.get("tokens_gen"), "tokens_prefill": ep.meta.get("tokens_prefill"),
        "flops": ep.meta.get("flops"),
    }
