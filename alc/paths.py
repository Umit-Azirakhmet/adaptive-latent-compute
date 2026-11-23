"""Machine-specific paths and device, loaded from ``configs/common/paths.yaml``.

No module hard-codes a model path or GPU. Everything goes through :func:`get_paths`::

    from alc.paths import get_paths
    p = get_paths()
    p.base_models["ouro"], p.adapters / "ouro_sft", p.outputs, p.device

Override order (later wins):

1. ``configs/common/paths.yaml`` or the YAML named by ``$ALC_PATHS``;
2. env vars ``ALC_MODEL_ROOT``, ``ALC_OUTPUTS``, ``ALC_DEVICE``, ``ALC_ADAPTERS``,
   ``ALC_OURO_PATH``, ``ALC_QWEN_PATH`` (and ``ALC_RL_CKPT_ROOT``, see :func:`rl_checkpoint_root`).

If ``ALC_MODEL_ROOT`` is set, paths in the file that live under the file's ``model_root``
are re-rooted under the new root. Relative ``base_models`` / ``adapters`` entries resolve
against ``model_root``; a relative ``outputs`` resolves against the repo root.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Optional, Union

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATHS_FILE = REPO_ROOT / "configs" / "common" / "paths.yaml"

# Hub ids of the two base models, as written in ``base/REVISIONS.txt``.
HUB_IDS = {"ouro": "ByteDance/Ouro-1.4B", "qwen": "Qwen/Qwen3-1.7B-Base"}


@dataclass(frozen=True)
class Paths:
    model_root: Path
    base_models: Dict[str, Path]
    adapters: Path
    outputs: Path
    device: str
    config_file: Optional[Path] = None
    revisions: Dict[str, str] = field(default_factory=dict)

    def base_revision(self, family: str) -> Optional[str]:
        """Exact commit sha of base model ``family`` ("ouro" | "qwen"), from REVISIONS.txt."""
        return self.revisions.get(HUB_IDS[family])


def _rebase(p: Path, old_root: Path, new_root: Path) -> Path:
    try:
        return new_root / p.relative_to(old_root)
    except ValueError:
        return p


def read_revisions(model_root: Union[str, Path]) -> Dict[str, str]:
    """Parse ``<model_root>/base/REVISIONS.txt`` (lines: ``<hub_id> <sha>``)."""
    f = Path(model_root) / "base" / "REVISIONS.txt"
    out: Dict[str, str] = {}
    if not f.is_file():
        return out
    for line in f.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and not line.lstrip().startswith("#"):
            out[parts[0]] = parts[1]
    return out


def load_paths(
    config_file: Optional[Union[str, Path]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Paths:
    """Load paths from YAML + env overrides (pure function; see module docstring)."""
    env = os.environ if env is None else env
    cfg_path = Path(config_file or env.get("ALC_PATHS") or DEFAULT_PATHS_FILE)
    if not cfg_path.is_absolute():
        cfg_path = (REPO_ROOT / cfg_path) if not cfg_path.exists() else cfg_path.resolve()
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    file_root = Path(raw["model_root"]).expanduser()
    model_root = Path(env["ALC_MODEL_ROOT"]).expanduser() if env.get("ALC_MODEL_ROOT") else file_root

    def under_root(value: Union[str, Path]) -> Path:
        p = Path(value).expanduser()
        if not p.is_absolute():
            return model_root / p
        return _rebase(p, file_root, model_root) if model_root != file_root else p

    base_models = {k: under_root(v) for k, v in (raw.get("base_models") or {}).items()}
    for fam, var in (("ouro", "ALC_OURO_PATH"), ("qwen", "ALC_QWEN_PATH")):
        if env.get(var):
            base_models[fam] = Path(env[var]).expanduser()
    adapters = Path(env["ALC_ADAPTERS"]).expanduser() if env.get("ALC_ADAPTERS") else under_root(
        raw.get("adapters", "adapters")
    )
    outputs = Path(env.get("ALC_OUTPUTS") or raw.get("outputs", "outputs")).expanduser()
    if not outputs.is_absolute():
        outputs = REPO_ROOT / outputs
    device = str(env.get("ALC_DEVICE") or raw.get("device", "cuda:0"))
    return Paths(
        model_root=model_root,
        base_models=base_models,
        adapters=adapters,
        outputs=outputs,
        device=device,
        config_file=cfg_path,
        revisions=read_revisions(model_root),
    )


def rl_checkpoint_root(
    cfg_value: Optional[Union[str, Path]] = None,
    paths: Optional["Paths"] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Path:
    """Where RL runs save adapters (``<root>/<run_id>`` final, ``<root>/<run_id>_steps/step_XXXX``).

    ``$ALC_RL_CKPT_ROOT`` (absolute, or relative to the repo root) > the run config's
    ``ckpt_root`` (absolute, or relative to ``<adapters>``, so ``load_policy("<ckpt_root>/<run_id>")``
    works by name) > ``<outputs>/checkpoints``.
    """
    env = os.environ if env is None else env
    p = paths or get_paths()
    if env.get("ALC_RL_CKPT_ROOT"):
        root = Path(env["ALC_RL_CKPT_ROOT"]).expanduser()
        return root if root.is_absolute() else REPO_ROOT / root
    if cfg_value:
        root = Path(cfg_value).expanduser()
        return root if root.is_absolute() else p.adapters / root
    return p.outputs / "checkpoints"


_CACHED: Optional[Paths] = None


def get_paths(refresh: bool = False) -> Paths:
    """Process-wide cached :func:`load_paths` (call with ``refresh=True`` after changing env)."""
    global _CACHED
    if _CACHED is None or refresh:
        _CACHED = load_paths()
    return _CACHED


def set_hf_offline() -> None:
    """Base models are local; never let transformers reach the hub (no re-downloads)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def resolve_device(device: Optional[str] = None) -> str:
    """``device`` argument > ``ALC_DEVICE`` / paths.yaml > ``cpu`` when CUDA is unavailable."""
    if device:
        return device
    dev = get_paths().device
    if dev.startswith("cuda"):
        try:
            import torch

            if not torch.cuda.is_available():
                return "cpu"
        except ImportError:  # pragma: no cover
            return "cpu"
    return dev
