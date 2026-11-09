"""RAGEN Sokoban episode rollout + official success evaluation (no RL training).

Success uses the upstream env ``info['success']`` flag
(``boxes_on_target == num_boxes``), matching RAGEN's SokobanEnv.
Action parsing follows RAGEN's ``<think>...<answer>...</answer>`` convention
with ``||``-separated actions (see ``config/envs.yaml`` SimpleSokoban).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from alc.jsonlog.jsonl_logger import JSONLLogger, TurnRecord
from alc.ouro.inference import GenerationConfig, OuroEngine
from alc.sokoban.ragen_import import load_sokoban_classes


SIMPLE_SOKOBAN_INSTRUCTION = """You are solving the Sokoban puzzle.
You are the player and you need to push all boxes to targets.
When you are right next to a box, you can push it by moving in the same direction.
You cannot push a box through a wall, and you cannot pull a box.
Output ONLY the required tags. Valid actions are Up, Down, Left, Right separated by ||.
Example: <answer>Right || Up</answer>
Do not write explanations outside the tags.
"""

ACTION_NAME_TO_ID = {"Up": 1, "Down": 2, "Left": 3, "Right": 4}


@dataclass
class SokobanEpisodeResult:
    sample_id: str
    seed: int
    success: bool
    total_reward: float
    turns: int
    num_actions: int
    history: List[Dict[str, Any]] = field(default_factory=list)
    metric_family: str = "ragen_sokoban"


def parse_ragen_actions(text: str, enable_think: bool = True) -> Tuple[str, List[str]]:
    """Parse RAGEN-style response into (normalized_response, action_names).

    Prefer the official ``<think>...<answer>...</answer>`` form when
    ``enable_think`` is set. Fall back to the first ``<answer>...</answer>``
    block so base models that omit think tags can still drive the env.
    """
    if enable_think:
        match = re.search(
            r"<think>(.*?)</think>\s*<answer>(.*?)</answer>",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        if match:
            think_content, action_content = match.group(1), match.group(2)
            normalized = (
                f"<think>{think_content.strip()}</think>"
                f"<answer>{action_content.strip()}</answer>"
            )
            actions = [a.strip() for a in action_content.split("||") if a.strip()]
            return normalized, actions

    # Prefer the last well-formed <answer>...</answer> block (handles nested junk).
    blocks = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    if not blocks:
        return text, []

    def _score(block: str) -> Tuple[int, int]:
        parts = [a.strip() for a in block.split("||") if a.strip()]
        valid = sum(1 for p in parts if p.strip().lower() in {"up", "down", "left", "right"})
        return (valid, -len(parts))

    action_content = max(blocks, key=_score)
    normalized = f"<answer>{action_content.strip()}</answer>"
    actions = [a.strip() for a in action_content.split("||") if a.strip()]
    # Drop non-action fragments from noisy generations.
    actions = [a for a in actions if a.strip().lower() in {"up", "down", "left", "right"} or a in ACTION_NAME_TO_ID]
    return normalized, actions


def map_actions(action_names: Sequence[str]) -> List[int]:
    ids = []
    for name in action_names:
        key = name.strip().capitalize()
        # Accept synonyms
        aliases = {"up": "Up", "down": "Down", "left": "Left", "right": "Right"}
        key = aliases.get(name.strip().lower(), key)
        if key in ACTION_NAME_TO_ID:
            ids.append(ACTION_NAME_TO_ID[key])
    return ids


def make_env(
    *,
    dim_room: Tuple[int, int] = (6, 6),
    num_boxes: int = 1,
    max_steps: int = 100,
    search_depth: int = 10,
):
    SokobanEnv, SokobanEnvConfig = load_sokoban_classes()
    cfg = SokobanEnvConfig(
        dim_room=dim_room,
        num_boxes=num_boxes,
        max_steps=max_steps,
        search_depth=search_depth,
        render_mode="text",
        observation_format="grid",
    )
    return SokobanEnv(cfg)


def build_messages(
    instruction: str,
    obs: str,
    history: List[Dict[str, Any]],
    *,
    enable_think: bool = True,
) -> List[Dict[str, str]]:
    fmt = (
        "<think>brief plan</think><answer>Right || Up</answer>"
        if enable_think
        else "<answer>Right || Up</answer>"
    )
    system = (
        f"You're a helpful assistant. {instruction}\n"
        f"Respond with EXACTLY this format and no other text: {fmt}"
    )
    messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
    # Reconstruct multi-turn context
    for h in history:
        messages.append({"role": "user", "content": f"Current state:\n{h['obs_before']}"})
        messages.append({"role": "assistant", "content": h["llm_response"]})
    messages.append({"role": "user", "content": f"Current state:\n{obs}"})
    return messages


def run_sokoban_episode(
    engine: OuroEngine,
    *,
    seed: int = 0,
    sample_id: Optional[str] = None,
    max_turn: int = 5,
    max_actions_per_traj: int = 10,
    enable_think: bool = True,
    gen_config: Optional[GenerationConfig] = None,
    logger: Optional[JSONLLogger] = None,
    env_kwargs: Optional[Dict[str, Any]] = None,
) -> SokobanEpisodeResult:
    gen_config = gen_config or GenerationConfig(
        max_new_tokens=128, do_sample=False, temperature=0.0
    )
    env = make_env(**(env_kwargs or {}))
    obs = env.reset(seed=seed)
    sample_id = sample_id or f"sokoban-seed{seed}"
    history: List[Dict[str, Any]] = []
    total_reward = 0.0
    num_actions = 0
    success = False
    done = False

    for turn in range(max_turn):
        if done or num_actions >= max_actions_per_traj:
            break
        messages = build_messages(
            SIMPLE_SOKOBAN_INSTRUCTION, obs, history, enable_think=enable_think
        )
        result = engine.generate_turn(messages, gen_config=gen_config)
        normalized, action_names = parse_ragen_actions(result.text, enable_think=enable_think)
        action_ids = map_actions(action_names)
        # Invalid format penalty (RAGEN-style): no valid actions this turn
        turn_reward = 0.0
        infos: List[Dict[str, Any]] = []
        obs_before = obs
        executed = []
        if not action_ids:
            turn_reward = -1.0
            infos.append({"action_is_valid": False, "success": False})
        else:
            for aid in action_ids:
                if num_actions >= max_actions_per_traj:
                    break
                obs, reward, done, info = env.step(aid)
                turn_reward += float(reward)
                num_actions += 1
                executed.append(aid)
                infos.append(info)
                success = bool(info.get("success", False))
                if done:
                    break

        total_reward += turn_reward
        step_rec = {
            "obs_before": obs_before,
            "obs_after": obs,
            "llm_raw": result.text,
            "llm_response": normalized,
            "actions": executed,
            "action_names": action_names,
            "reward": turn_reward,
            "info": infos[-1] if infos else {},
            "success": success,
        }
        history.append(step_rec)
        if logger is not None:
            logger.log(
                TurnRecord(
                    benchmark="ragen_sokoban",
                    sample_id=sample_id,
                    turn=turn,
                    observation=obs_before,
                    action={"names": action_names, "ids": executed, "raw": result.text},
                    tool_feedback=infos[-1] if infos else {"action_is_valid": False},
                    depth=result.depth,
                    generated_tokens=result.generated_tokens,
                    latency_s=result.latency_s,
                    reward=turn_reward,
                    success=success,
                    compute=result.compute,
                    prompt_tokens=result.prompt_tokens,
                    metric_family="ragen_sokoban",
                    episode_done=done or success,
                    meta={"seed": seed, "num_actions": num_actions},
                )
            )
        if done or success:
            break

    env.close()
    return SokobanEpisodeResult(
        sample_id=sample_id,
        seed=seed,
        success=success,
        total_reward=total_reward,
        turns=len(history),
        num_actions=num_actions,
        history=history,
    )
