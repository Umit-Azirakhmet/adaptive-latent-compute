"""Import RAGEN Sokoban env without executing package ``__init__`` (avoids verl/hydra).

Vendor code under ``third_party/RAGEN`` is not modified. We only load the
Sokoban-related modules needed for Task A episode rollouts.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
RAGEN_ROOT = Path(__import__("os").environ.get("RAGEN_ROOT", REPO_ROOT / "third_party" / "RAGEN"))


def _ensure_pkg(name: str) -> types.ModuleType:
    if name in sys.modules:
        return sys.modules[name]  # type: ignore
    mod = types.ModuleType(name)
    mod.__path__ = []  # type: ignore[attr-defined]
    sys.modules[name] = mod
    return mod


def _load(name: str, path: Path) -> Any:
    if name in sys.modules and getattr(sys.modules[name], "__file__", None) == str(path):
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_sokoban_classes() -> Tuple[Any, Any]:
    if not RAGEN_ROOT.is_dir():
        raise FileNotFoundError(f"RAGEN checkout missing at {RAGEN_ROOT}")

    # Ensure third_party/RAGEN is importable for relative paths inside modules.
    root_str = str(RAGEN_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    _ensure_pkg("ragen")
    _ensure_pkg("ragen.env")
    _ensure_pkg("ragen.env.sokoban")

    _dwb, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # keep vendor tree pristine
    try:
        return _load_all()
    finally:
        sys.dont_write_bytecode = _dwb


def _load_all() -> Tuple[Any, Any]:
    _load("ragen.utils", RAGEN_ROOT / "ragen" / "utils.py")
    _load("ragen.env.base", RAGEN_ROOT / "ragen" / "env" / "base.py")
    config_mod = _load(
        "ragen.env.sokoban.config", RAGEN_ROOT / "ragen" / "env" / "sokoban" / "config.py"
    )
    # utils.py used by env
    _load("ragen.env.sokoban.utils", RAGEN_ROOT / "ragen" / "env" / "sokoban" / "utils.py")
    env_mod = _load("ragen.env.sokoban.env", RAGEN_ROOT / "ragen" / "env" / "sokoban" / "env.py")
    return env_mod.SokobanEnv, config_mod.SokobanEnvConfig
