"""Build the trainable RL policy and save / restore RL checkpoints.

LoRA choice (RQ2.1 §4 asks to pick one and document it): **merged SFT + new adapter**.
The SFT adapter (e.g. ``qwen_sft``) is merged into the bf16 base weights; a fresh LoRA
(r=16, α=32, all attention + MLP projections, B initialised to 0) is trained on top.

* Step 0 policy == the SFT policy exactly.
* The KL reference (= SFT) is the same model with the RL adapter disabled
  (:func:`alc.rl.scoring.adapter_disabled`), so no second model copy is needed (fits 24 GB).

A saved RL adapter's ``ALC_CARD.json`` carries ``parent_adapter``; :func:`alc.models.load_policy`
merges the parent first, then loads the RL adapter, so ``load_policy(<ckpt dir>)`` works
in every evaluation script.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import random
import stat
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from alc.rl.config import GRPOConfig


def build_rl_policy(cfg: GRPOConfig, device: Optional[str] = None) -> Any:
    from peft import LoraConfig, get_peft_model

    from alc.models import load_policy, resolve

    if cfg.lora_init != "merge_sft_new_adapter":
        raise ValueError(f"unsupported lora_init {cfg.lora_init!r}")
    eng = load_policy(cfg.init_policy, device=device, depth=cfg.depth, merge=True, dtype=getattr(torch, cfg.dtype))
    base = eng.model
    for p in base.parameters():
        p.requires_grad_(False)
    if cfg.gradient_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.config.use_cache = False
    lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=list(cfg.lora_targets), bias="none", task_type="CAUSAL_LM")
    eng.model = get_peft_model(base, lcfg)
    disable_dropout(eng.model)
    eng.refresh_param_counts()
    if eng.family == "ouro":
        eng._install_exit_hook()
        eng.set_depth(cfg.depth, exit_threshold=1.0)
    r = resolve(cfg.init_policy)
    eng.rl_parent = {"name": r["name"], "adapter": str(r["adapter"]) if r["adapter"] else None,
                     "family": r["family"]}
    eng.rl_lora_config = lcfg
    eng.name = cfg.run_id or f"{eng.family}_grpo"
    return eng


def disable_dropout(model: torch.nn.Module) -> None:
    """Dropout off everywhere so rollout-time and update-time log-probs agree (ratio = 1)."""
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0


def trainable_parameters(engine: Any):
    return [p for p in engine.model.parameters() if p.requires_grad]


def card_for(engine: Any, cfg: GRPOConfig, *, step: int, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from alc.paths import get_paths
    from alc.sft.train import git_commit
    from alc.paths import REPO_ROOT

    fam = engine.family
    p = get_paths()
    hub = {"ouro": "ByteDance/Ouro-1.4B", "qwen": "Qwen/Qwen3-1.7B-Base"}[fam]
    card = {
        "name": cfg.run_id,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "method": cfg.loss,
        "base_model": {"hub_id": hub, "revision": p.base_revision(fam), "local_path": str(p.base_models[fam])},
        "trust_remote_code": fam == "ouro",
        "parent_adapter": engine.rl_parent["adapter"],
        "parent_name": engine.rl_parent["name"],
        "adapter": {"type": "lora", "r": cfg.lora_r, "alpha": cfg.lora_alpha, "dropout": cfg.lora_dropout,
                    "target_modules": cfg.lora_targets, "on_top_of": "parent adapter merged into base"},
        "ouro_training_depth": cfg.depth if fam == "ouro" else None,
        "step": step,
        "episodes_seen": step * cfg.episodes_per_step,
        "hyperparameters": cfg.to_dict(),
        "git_commit": git_commit(REPO_ROOT),
        "gpu": getattr(engine, "gpu", None),
        "load": "from alc.models import load_policy; load_policy('<this dir>')",
    }
    card.update(extra or {})
    return card


def make_group_readable(path: Path) -> None:
    """``chmod -R g+rX``: group read everywhere, group execute on directories (and on files
    that are already executable). Entries we may not chmod (other owners) are skipped."""
    path = Path(path)
    for f in [path, *path.rglob("*")]:
        if f.is_symlink():
            continue
        try:
            mode = stat.S_IMODE(f.stat().st_mode)
            add = stat.S_IRGRP
            if f.is_dir() or mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH):
                add |= stat.S_IXGRP
            os.chmod(f, mode | add)
        except PermissionError:
            pass


def check_not_protected(out_dir: Path) -> None:
    """Never write an RL checkpoint into (or above) the shared, read-only SFT adapters."""
    from alc.paths import get_paths

    out = Path(out_dir).resolve()
    adapters = get_paths().adapters.resolve()
    for name in ("ouro_sft", "qwen_sft"):
        sft = adapters / name
        if out == adapters or out == sft or sft in out.parents:
            raise ValueError(f"refusing to write an RL checkpoint to {out} (protected SFT adapters)")


def save_checkpoint(engine: Any, out_dir: Path, cfg: GRPOConfig, *, step: int, optimizer: Any = None,
                    extra_card: Optional[Dict[str, Any]] = None, trainer_state: Optional[Dict[str, Any]] = None) -> Path:
    out_dir = Path(out_dir)
    check_not_protected(out_dir)
    new_parents = [d for d in out_dir.parents if not d.exists()]
    out_dir.mkdir(parents=True, exist_ok=True)
    engine.model.save_pretrained(str(out_dir))
    (out_dir / "ALC_CARD.json").write_text(json.dumps(card_for(engine, cfg, step=step, extra=extra_card), indent=2,
                                                      default=str))
    if optimizer is not None:
        torch.save({"step": step, "optimizer": optimizer.state_dict(), "python_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    **(trainer_state or {})}, out_dir / "trainer_state.pt")
    make_group_readable(out_dir)
    for d in new_parents:  # parents this save created (e.g. <root>, <run_id>_steps)
        os.chmod(d, stat.S_IMODE(d.stat().st_mode) | stat.S_IRGRP | stat.S_IXGRP)
    return out_dir


def load_rl_weights(engine: Any, ckpt_dir: Path) -> None:
    """Load a saved RL adapter's weights into the (already built) trainable policy."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    sd = load_file(str(Path(ckpt_dir) / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(engine.model, sd)
    unexpected = list(getattr(res, "unexpected_keys", []))
    missing = [k for k in getattr(res, "missing_keys", []) if "lora_" in k]
    if unexpected or missing:
        raise RuntimeError(f"adapter at {ckpt_dir} does not match the policy (LoRA config changed?): "
                           f"unexpected={unexpected[:5]} missing={missing[:5]}")
