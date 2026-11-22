"""One entry point for teammates: load a policy engine (base model + optional LoRA adapter).

    from alc.models import load_policy
    pol = load_policy("ouro_sft", depth=2)        # adapters/ouro_sft on top of base Ouro, d=2
    pol = load_policy("qwen_sft")                 # adapters/qwen_sft on top of Qwen3-1.7B-Base
    pol = load_policy("ouro_base")                # base Ouro, no adapter
    pol = load_policy("/path/to/adapter_dir")     # any adapter dir with ALC_CARD.json / adapter_config.json
    pol = load_policy("ouro_sft", trainable=True) # un-merged PEFT model with trainable LoRA (RL)

Names resolve to ``<adapters>/<name>`` (``configs/common/paths.yaml``); ``*_base`` means the
base model from ``base_models``. Base weights are always the local ones from paths.yaml
(never the hub). The adapter's ``ALC_CARD.json`` is attached as ``engine.card``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Union

from alc.paths import get_paths


def _family_of(path: Path, card: Optional[Dict[str, Any]]) -> str:
    if card and card.get("name", "").startswith(("ouro", "qwen")):
        return card["name"].split("_")[0]
    if card and "base_model" in card:
        return "ouro" if "Ouro" in card["base_model"].get("hub_id", "") else "qwen"
    cfg = path / "adapter_config.json"
    if cfg.exists():
        base = json.loads(cfg.read_text()).get("base_model_name_or_path", "")
        return "ouro" if "ouro" in base.lower() else "qwen"
    mcfg = path / "config.json"
    if mcfg.exists():
        mt = json.loads(mcfg.read_text()).get("model_type", "")
        return "ouro" if mt == "ouro" else "qwen"
    raise ValueError(f"cannot tell the model family of {path}")


def resolve(name_or_path: Union[str, Path]) -> Dict[str, Any]:
    """Return ``{"family", "adapter": Path|None, "base": Path, "name"}`` for a name or path."""
    p = get_paths()
    s = str(name_or_path)
    if s in ("ouro_base", "qwen_base"):
        fam = s.split("_")[0]
        return {"family": fam, "adapter": None, "base": p.base_models[fam], "name": s}
    path = Path(s)
    if not path.exists():
        path = p.adapters / s
    if not path.exists():
        raise FileNotFoundError(f"no adapter named {s!r} under {p.adapters} and no such path")
    card = json.loads((path / "ALC_CARD.json").read_text()) if (path / "ALC_CARD.json").exists() else None
    fam = _family_of(path, card)
    if (path / "adapter_config.json").exists():
        return {"family": fam, "adapter": path, "base": p.base_models[fam], "name": path.name, "card": card}
    return {"family": fam, "adapter": None, "base": path, "name": path.name, "card": card}


def load_policy(
    name_or_path: Union[str, Path],
    device: Optional[str] = None,
    depth: Optional[int] = None,
    *,
    trainable: bool = False,
    merge: bool = True,
    exit_threshold: float = 1.0,
    dtype: Any = None,
):
    """Load an :class:`~alc.ouro.inference.OuroEngine` / :class:`~alc.qwen.inference.QwenEngine`.

    Args:
        name_or_path: ``"ouro_sft"``, ``"qwen_sft"``, ``"ouro_base"``, ``"qwen_base"``, another
            adapter name under ``adapters/``, or an explicit adapter / base-model directory.
        device: e.g. ``"cuda:0"``; default from paths.yaml / ``ALC_DEVICE``.
        depth: Ouro loops (1..4, default 4). Ignored by Qwen.
        trainable: keep an un-merged PEFT model with trainable LoRA weights (RL fine-tuning).
        merge: for inference, merge LoRA into the base weights (faster generation).
        exit_threshold: Ouro exit gate (< 1 enables it; ``depth`` = max loops).
    """
    r = resolve(name_or_path)
    parent = (r.get("card") or {}).get("parent_adapter")
    if parent and r["adapter"] is not None:
        # Stacked RL checkpoint (alc/rl/policy_setup.py): merge the parent (SFT) adapter
        # into the base first, then load this adapter on top.
        eng = load_policy(parent, device=device, depth=depth, merge=True, exit_threshold=exit_threshold, dtype=dtype)
        from peft import PeftModel

        eng.model = PeftModel.from_pretrained(eng.model, str(r["adapter"]), is_trainable=trainable)
        if merge and not trainable:
            eng.model = eng.model.merge_and_unload()
        eng.model.eval()
        eng.name = r["name"]
        eng.card = r.get("card")
        eng.adapter_path = str(r["adapter"])
        eng.parent_adapter_path = str(parent)
        eng.refresh_param_counts()
        if r["family"] == "ouro":
            eng._install_exit_hook()
            eng.set_depth(eng.depth, exit_threshold=eng.exit_threshold)
        return eng
    if r["family"] == "ouro":
        from alc.ouro.inference import OuroEngine

        eng = OuroEngine(r["base"], depth=depth or 4, device=device, dtype=dtype, name=r["name"],
                         exit_threshold=exit_threshold)
    else:
        from alc.qwen.inference import QwenEngine

        eng = QwenEngine(r["base"], device=device, dtype=dtype, name=r["name"])
    eng.card = r.get("card")
    if r["adapter"] is not None:
        from peft import PeftModel

        card = r.get("card") or {}
        want = (card.get("base_model") or {}).get("revision")
        have = get_paths().base_revision(r["family"])
        if want and have and want != have:
            warnings.warn(f"adapter {r['name']} was trained on base revision {want}, local base is {have}")
        eng.model = PeftModel.from_pretrained(eng.model, str(r["adapter"]), is_trainable=trainable)
        if merge and not trainable:
            eng.model = eng.model.merge_and_unload()
        eng.model.eval()
        eng.adapter_path = str(r["adapter"])
        eng.refresh_param_counts()
        if r["family"] == "ouro":
            eng._install_exit_hook()
            eng.set_depth(eng.depth, exit_threshold=eng.exit_threshold)
    return eng
