"""GRPO run configuration (RQ2.1 §4; shared with RQ2.2 via ``configs/common/grpo_config.yaml``).

Run YAMLs name a base file with ``base:`` (path relative to the repo root); mappings are
deep-merged, the run file wins. Chains are allowed (``base`` inside a base).

    cfg = load_config("experiments/rq2_1_qwen_grpo/configs/grpo_sokoban.yaml",
                      overrides={"seed": 1})
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

from alc.paths import REPO_ROOT

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class GRPOConfig:
    # ---- run identity -------------------------------------------------------------
    run_id: str = ""
    study: str = "rq2_1_qwen_grpo"
    env: str = "sokoban"                    # sokoban | nestful
    init_policy: str = "qwen_sft"           # load_policy name/path of the SFT starting point
    loss: str = "grpo"                      # grpo | rltt (RQ2.2 plug-in)
    loss_kwargs: Dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    depth: int = 4                          # Ouro loops (gate off); ignored by Qwen

    # ---- GRPO -----------------------------------------------------------------------
    group_size: int = 8                     # G episodes per task
    tasks_per_step: int = 16                # B tasks per step
    steps: int = 200
    ppo_epochs: int = 1
    num_minibatches: int = 1                # optimizer steps per PPO epoch
    clip_eps: float = 0.2
    kl_beta: float = 0.02
    kl_estimator: str = "k3"                # k3 (GRPO paper) | k1
    adv_eps: float = 1e-6
    adv_std: str = "unbiased"               # unbiased (torch.std) | population
    drop_zero_var_groups: bool = True

    # ---- optimizer ----------------------------------------------------------------
    lr: float = 1e-5
    warmup_steps: int = 10
    lr_schedule: str = "constant"           # constant after linear warm-up
    weight_decay: float = 0.0
    adam_betas: List[float] = field(default_factory=lambda: [0.9, 0.999])
    grad_clip: float = 1.0

    # ---- LoRA ---------------------------------------------------------------------
    # "merge_sft_new_adapter": the SFT adapter is merged into the base weights and a
    # fresh LoRA (B=0, so step 0 == SFT) is trained on top. Reference = the same model
    # with the new adapter disabled (exactly the SFT policy, no second copy in memory).
    lora_init: str = "merge_sft_new_adapter"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0               # 0 so the PPO ratio is exactly 1 on-policy
    lora_targets: List[str] = field(default_factory=lambda: list(LORA_TARGETS))
    gradient_checkpointing: bool = True
    dtype: str = "bfloat16"

    # ---- rollouts -----------------------------------------------------------------
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0                          # 0 = off (sample from the full policy)
    rollout_batch_size: int = 32            # max concurrent sequences per generate() call
    rollout_batch_tokens: Optional[int] = None  # max padded (prompt+new) tokens per generate() call
    batched_generation: Union[bool, str] = "auto"  # auto: True for qwen, False for ouro
    max_turns: Optional[int] = None         # None = env default (01 §3)
    max_new_tokens: Optional[int] = None    # None = env default (16 Sokoban / 128 NESTful)

    # ---- update micro-batching (memory only; the update is identical) -------------
    micro_batch_tokens: int = 12288         # padded tokens (B x T) per forward
    micro_batch_size: int = 16              # max sequences per forward

    # ---- rewards (RQ2.1 §3; RQ2.2 uses exactly the same) ---------------------------
    rewards: Dict[str, float] = field(default_factory=dict)

    # ---- curriculum (RQ2.1 §2) ----------------------------------------------------
    curriculum: Dict[str, Any] = field(default_factory=dict)

    # ---- validation / checkpoints / logging ----------------------------------------
    val_every: int = 25
    val_at_start: bool = True               # step-0 val = the SFT baseline
    val: Dict[str, Any] = field(default_factory=dict)   # {difficulties: [...], n_per_difficulty: N}
    save_every: int = 50
    ckpt_root: Optional[str] = None         # RL adapters; relative = under <adapters>; None = <outputs>/checkpoints
                                            # ($ALC_RL_CKPT_ROOT wins; alc.paths.rl_checkpoint_root)
    keep_rollouts: bool = True              # write every training episode to rollouts.jsonl
    wandb: Dict[str, Any] = field(default_factory=lambda: {"enabled": False, "project": "alc"})
    gate: Optional[str] = None              # "g2" for the pilot: report the G2 pass check
    # diagnostics only (never change the update): per-loop gradient norms of the loss's
    # loop terms (RLTT, spec §7) on one random micro-batch every N steps (0 = off), and
    # per-loop readouts of the greedy val turns (looped models, spec §7)
    grad_probe_every: int = 0
    val_loop_readouts: bool = True

    # ---- meta -----------------------------------------------------------------------
    frozen: bool = False
    notes: str = ""

    @property
    def episodes_per_step(self) -> int:
        return self.group_size * self.tasks_per_step

    @property
    def rollout_budget(self) -> int:
        """The matched quantity for RQ2.2: steps x B x G episodes."""
        return self.steps * self.episodes_per_step

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def deep_merge(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(path: Union[str, Path]) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_raw(path: Union[str, Path], _seen: Optional[set] = None) -> Dict[str, Any]:
    """YAML with ``base:`` inheritance resolved (bases listed in ``_bases``)."""
    p = _resolve(path).resolve()
    _seen = _seen or set()
    if p in _seen:
        raise ValueError(f"config inheritance cycle at {p}")
    _seen.add(p)
    raw = yaml.safe_load(p.read_text()) or {}
    base = raw.pop("base", None)
    if base is None:
        raw["_bases"] = [str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)]
        return raw
    parent = load_raw(base, _seen)
    bases = parent.pop("_bases", [])
    merged = deep_merge(parent, raw)
    merged["_bases"] = bases + [str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)]
    return merged


def config_from_dict(raw: Dict[str, Any]) -> GRPOConfig:
    names = {f.name for f in fields(GRPOConfig)}
    unknown = sorted(set(raw) - names - {"_bases"})
    if unknown:
        raise ValueError(f"unknown GRPO config keys: {unknown}")
    return GRPOConfig(**{k: v for k, v in raw.items() if k in names})


def load_config(path: Union[str, Path], overrides: Optional[Dict[str, Any]] = None) -> GRPOConfig:
    raw = load_raw(path)
    if overrides:
        raw = deep_merge(raw, overrides)
    cfg = config_from_dict(raw)
    cfg.notes = (cfg.notes + " " if cfg.notes else "") + f"[config chain: {' -> '.join(raw.get('_bases', []))}]"
    return cfg
