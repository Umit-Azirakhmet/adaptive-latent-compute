"""RAGEN Sokoban episode rollout + official success evaluation (no RL training).

Success uses the upstream env ``info['success']`` flag
(``boxes_on_target == num_boxes``), matching RAGEN's SokobanEnv.

Prompt / action protocol follows RAGEN's SimpleSokoban + agent_proxy defaults:
  - env instruction from ``config/envs.yaml`` (SimpleSokoban)
  - ``action_sep = "||"``, ``max_actions_per_turn = 2``, ``max_turn = 5``
  - ``max_actions_per_traj = 10``
  - format tags ``<think>...<answer>...</answer>`` (think optional)
  - assistant prefill of ``<answer>`` / ``<think>`` as in ``ctx_manager.py``
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from alc.jsonlog.jsonl_logger import JSONLLogger, TurnRecord
from alc.ouro.inference import GenerationConfig, OuroEngine
from alc.sokoban.ragen_import import load_sokoban_classes


# Based on RAGEN SimpleSokoban (config/envs.yaml) rules/format. The concrete
# "Right || Right || Up" few-shot in upstream biases untuned base models to
# parrot Right; we keep the same action space / tags / || separator but use a
# direction-balanced format hint (prompting only; benchmark rules unchanged).
SIMPLE_SOKOBAN_INSTRUCTION = """You are solving the Sokoban puzzle.
You are the player and you need to push all boxes to targets.
When you are right next to a box, you can push it by moving in the same direction.
You cannot push a box through a wall, and you cannot pull a box.
Grid legend: #=wall, _=empty, O=target, X=box, √=box on target, P=player, S=player on target.
Find P (player), X (box), and O (target). Choose the move that pushes X onto O (or moves P beside X first).
Valid action tokens (exactly these spellings): Up, Down, Left, Right.
Format: put ONE action inside <answer>...</answer> (or two joined by ||).
Format demos only (NOT solutions): <answer>Up</answer> <answer>Down</answer> <answer>Left</answer> <answer>Right</answer>.
Read the CURRENT grid and pick the correct direction. No explanations.
"""

GRID_LEGEND = (
    "Legend: # wall | _ empty | O target | X box | √ box-on-target | P player | S player-on-target"
)

ACTION_NAME_TO_ID = {"Up": 1, "Down": 2, "Left": 3, "Right": 4}
VALID_ACTION_NAMES = set(ACTION_NAME_TO_ID)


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
    valid_action_turns: int = 0
    total_latency_s: float = 0.0
    total_flops_estimate: float = 0.0


def parse_ragen_actions(
    text: str,
    *,
    enable_think: bool = True,
    max_actions_per_turn: int = 2,
) -> Tuple[str, List[str]]:
    """Parse RAGEN-style response into (normalized_response, action_names).

    Prefer the official ``<think>...<answer>...</answer>`` form when
    ``enable_think`` is set. Fall back to the best ``<answer>...</answer>``
    block so base models that nest junk tags can still drive the env.
    Truncates to ``max_actions_per_turn`` (RAGEN agent_proxy default: 2).
    """
    action_content: Optional[str] = None
    think_content = ""

    if enable_think:
        match = re.search(
            r"<think>(.*?)</think>\s*<answer>(.*?)</answer>",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        if match:
            think_content, action_content = match.group(1), match.group(2)

    if action_content is None:
        blocks = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
        if blocks:

            def _score(block: str) -> Tuple[int, int]:
                parts = [a.strip() for a in block.split("||") if a.strip()]
                valid = sum(
                    1
                    for p in parts
                    if p.strip().lower() in {"up", "down", "left", "right"}
                )
                return (valid, -len(parts))

            action_content = max(blocks, key=_score)
        else:
            # Prefill + stop_strings may yield "<answer>Up || Up" without a close tag,
            # or "Up || Up</answer>" without an open tag.
            unclosed = re.search(
                r"<answer>\s*(.*)$", text, re.DOTALL | re.IGNORECASE
            )
            bare = re.match(
                r"^\s*((?:Up|Down|Left|Right)(?:\s*\|\|\s*(?:Up|Down|Left|Right))*)\s*(?:</answer>)?",
                text,
                re.IGNORECASE,
            )
            if unclosed and unclosed.group(1).strip():
                action_content = unclosed.group(1)
                action_content = re.split(
                    r"</answer>", action_content, flags=re.IGNORECASE
                )[0]
            elif bare:
                action_content = bare.group(1)
            else:
                return text, []

    raw_parts = [a.strip() for a in action_content.split("||") if a.strip()]
    actions: List[str] = []
    for part in raw_parts:
        key = part.strip().capitalize()
        aliases = {"up": "Up", "down": "Down", "left": "Left", "right": "Right"}
        key = aliases.get(part.strip().lower(), key)
        if key in VALID_ACTION_NAMES:
            actions.append(key)
    actions = actions[: max(0, int(max_actions_per_turn))]

    if enable_think and think_content is not None and "<think>" in text.lower():
        normalized = (
            f"<think>{think_content.strip()}</think>"
            f"<answer>{(' || ').join(actions)}</answer>"
        )
    else:
        normalized = f"<answer>{(' || ').join(actions)}</answer>"
    return normalized, actions


def map_actions(action_names: Sequence[str]) -> List[int]:
    ids = []
    for name in action_names:
        aliases = {"up": "Up", "down": "Down", "left": "Left", "right": "Right"}
        key = aliases.get(name.strip().lower(), name.strip().capitalize())
        if key in ACTION_NAME_TO_ID:
            ids.append(ACTION_NAME_TO_ID[key])
    return ids


def make_env(
    *,
    dim_room: Tuple[int, int] = (6, 6),
    num_boxes: int = 1,
    max_steps: int = 100,
    search_depth: int = 10,
    observation_format: str = "grid",
    render_mode: str = "text",
):
    SokobanEnv, SokobanEnvConfig = load_sokoban_classes()
    cfg = SokobanEnvConfig(
        dim_room=dim_room,
        num_boxes=num_boxes,
        max_steps=max_steps,
        search_depth=search_depth,
        render_mode=render_mode,
        observation_format=observation_format,
    )
    return SokobanEnv(cfg)


def build_messages(
    instruction: str,
    obs: str,
    history: List[Dict[str, Any]],
    *,
    enable_think: bool = True,
    actions_left: Optional[int] = None,
) -> List[Dict[str, str]]:
    # Match RAGEN ctx_manager FORMAT_PROMPT (placeholder, not a concrete move).
    fmt = (
        "<think> [Your thoughts] </think> <answer> [your answer] </answer>"
        if enable_think
        else "<answer> [your answer] </answer>"
    )
    system = (
        f"You're a helpful assistant. {instruction}\n"
        f"Respond with EXACTLY this format and no other text: {fmt}"
    )
    messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
    for h in history:
        messages.append({"role": "user", "content": _user_obs(h["obs_before"])})
        messages.append({"role": "assistant", "content": h["llm_response"]})
    left = "" if actions_left is None else f"\nActions left this episode: {actions_left}."
    messages.append({"role": "user", "content": _user_obs(obs) + left})
    return messages


def _user_obs(obs: str) -> str:
    return f"Current state:\n{obs}\n{GRID_LEGEND}"


def _generate_with_answer_prefill(
    engine: OuroEngine,
    messages: List[Dict[str, str]],
    *,
    enable_think: bool,
    gen_config: GenerationConfig,
):
    """RAGEN-style constrained prompting: prefill opening tag, stop on close."""
    prompt = engine.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    prefill = "<think>" if enable_think else "<answer>"
    # Stop when the answer block closes (and optionally think→answer handoff noise).
    stops = list(gen_config.stop_strings or [])
    if "</answer>" not in stops:
        stops.append("</answer>")
    gen = GenerationConfig(
        max_new_tokens=gen_config.max_new_tokens,
        temperature=gen_config.temperature,
        top_p=gen_config.top_p,
        top_k=gen_config.top_k,
        do_sample=gen_config.do_sample,
        repetition_penalty=gen_config.repetition_penalty,
        stop_strings=stops,
        stop_on_complete_json_array=False,
    )
    result = engine.generate(prompt + prefill, gen_config=gen)
    # Reconstruct full text as if the model emitted the opening tag.
    full_text = prefill + result.text
    if "</answer>" not in full_text.lower():
        # stop_strings may strip the stop token; ensure a closable block for parser.
        if "<answer>" in full_text.lower() and not full_text.rstrip().endswith("</answer>"):
            full_text = full_text.rstrip() + "</answer>"
    result.text = full_text
    return result


def run_sokoban_episode(
    engine: OuroEngine,
    *,
    seed: int = 0,
    sample_id: Optional[str] = None,
    max_turn: int = 5,
    max_actions_per_traj: int = 10,
    max_actions_per_turn: int = 2,
    enable_think: bool = False,
    use_answer_prefill: bool = True,
    gen_config: Optional[GenerationConfig] = None,
    logger: Optional[JSONLLogger] = None,
    env_kwargs: Optional[Dict[str, Any]] = None,
    instruction: str = SIMPLE_SOKOBAN_INSTRUCTION,
) -> SokobanEpisodeResult:
    gen_config = gen_config or GenerationConfig(
        max_new_tokens=64, do_sample=False, temperature=0.0, stop_strings=["</answer>"]
    )
    env = make_env(**(env_kwargs or {}))
    obs = env.reset(seed=seed)
    sample_id = sample_id or f"sokoban-seed{seed}"
    history: List[Dict[str, Any]] = []
    total_reward = 0.0
    num_actions = 0
    success = False
    done = False
    valid_action_turns = 0
    total_latency = 0.0
    total_flops = 0.0

    for turn in range(max_turn):
        if done or num_actions >= max_actions_per_traj:
            break
        actions_left = max_actions_per_traj - num_actions
        messages = build_messages(
            instruction,
            obs,
            history,
            enable_think=enable_think,
            actions_left=actions_left,
        )
        if use_answer_prefill:
            result = _generate_with_answer_prefill(
                engine, messages, enable_think=enable_think, gen_config=gen_config
            )
        else:
            result = engine.generate_turn(messages, gen_config=gen_config)
        total_latency += float(result.latency_s)
        flops = (result.compute or {}).get("flops_estimate") or 0.0
        total_flops += float(flops)

        normalized, action_names = parse_ragen_actions(
            result.text,
            enable_think=enable_think,
            max_actions_per_turn=max_actions_per_turn,
        )
        action_ids = map_actions(action_names)
        turn_reward = 0.0
        infos: List[Dict[str, Any]] = []
        obs_before = obs
        executed: List[int] = []
        if not action_ids:
            turn_reward = -1.0
            infos.append({"action_is_valid": False, "success": False})
        else:
            valid_action_turns += 1
            for aid in action_ids:
                if num_actions >= max_actions_per_traj:
                    break
                obs, reward, done, info = env.step(aid)
                turn_reward += float(reward)
                num_actions += 1
                executed.append(aid)
                infos.append(info)
                success = bool(info.get("success", False))
                # Upstream gym marks done on solve; also stop on success explicitly.
                if done or success:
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
            "latency_s": result.latency_s,
            "flops_estimate": flops,
            "generated_tokens": result.generated_tokens,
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
                    meta={
                        "seed": seed,
                        "num_actions": num_actions,
                        "max_actions_per_turn": max_actions_per_turn,
                        "use_answer_prefill": use_answer_prefill,
                    },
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
        valid_action_turns=valid_action_turns,
        total_latency_s=total_latency,
        total_flops_estimate=total_flops,
    )
