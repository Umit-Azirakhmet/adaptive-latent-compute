"""Model- and env-agnostic episode runner that logs TurnRecord / EpisodeRecord (01 §9).

    ep, turns = run_episode(engine, SokobanTask(), seed, "easy", depth=2, logger=lg,
                            run_meta={"run_id": "...", "study": "common_setup", "split": "val"})
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

from alc.interfaces.policy import GenerationConfig, merge_gen_config
from alc.jsonlog.jsonl_logger import EpisodeRecord, TurnRecord, episode_record_from_turns


def run_episode(
    engine: Any,
    env: Any,
    seed: Union[int, str],
    difficulty: Optional[str] = None,
    *,
    depth: Optional[int] = None,
    gen_config: Optional[GenerationConfig] = None,
    logger: Any = None,
    run_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[EpisodeRecord, List[TurnRecord]]:
    run_meta = dict(run_meta or {})
    env.reset(seed, difficulty)
    gen = merge_gen_config(env.gen_config(), gen_config)
    turns: List[TurnRecord] = []
    done = False
    info: Dict[str, Any] = {}
    gate = getattr(engine, "gate_mode", False)
    while not done:
        ctx = env.context()
        res = engine.generate(ctx, gen, depth=depth)
        obs, reward, done, info = env.step(res.text)
        rec = TurnRecord(
            benchmark=env.name,
            sample_id=env.instance_id,
            turn=len(turns),
            observation=ctx.obs_text,
            action=res.text,
            tool_feedback=info.get("feedback") or {k: info.get(k) for k in ("action", "optimal_actions", "dist_after")},
            depth=res.depth,
            generated_tokens=res.generated_tokens,
            latency_s=res.latency_s,
            reward=reward,
            success=bool(info.get("success")),
            compute=res.compute,
            prompt_tokens=res.prompt_tokens,
            metric_family=info.get("metric_family", "ragen_sokoban" if env.name == "sokoban" else env.name),
            episode_done=done,
            meta={"realized_loops": res.realized_loops, "kind": info.get("kind"),
                  "correct_lenient": info.get("correct_lenient")},
            model=getattr(engine, "name", None),
            depth_policy="gate" if gate else "fixed",
            gpu=getattr(engine, "gpu", None),
            difficulty=env.difficulty,
            seed=seed if isinstance(seed, int) else None,
            turn_type=info.get("turn_type"),
            correct=info.get("correct"),
            C_compute_turn=res.compute.get("c_compute_turn"),
            flops_estimate=res.compute.get("flops_estimate"),
            valid_format=bool(info.get("valid")),
            **{k: v for k, v in run_meta.items() if k in ("run_id", "study", "method", "split", "role")},
        )
        turns.append(rec)
        if logger is not None:
            logger.log(rec)
    ep = episode_record_from_turns(turns, solved=bool(info.get("success")),
                                   d_max=getattr(engine, "d_max", 4) if getattr(engine, "supports_depth", False) else None,
                                   meta={"max_turns": env.max_turns})
    if logger is not None:
        logger.log(ep)
    return ep, turns
