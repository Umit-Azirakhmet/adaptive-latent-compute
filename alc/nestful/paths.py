"""Locate the pinned NESTful vendor checkout without modifying it."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NESTFUL_ROOT = Path(os.environ.get("NESTFUL_ROOT", REPO_ROOT / "third_party" / "NESTFUL"))
NESTFUL_SRC = NESTFUL_ROOT / "src"
NESTFUL_DATA = NESTFUL_ROOT / "data_v2" / "nestful_data.jsonl"
NESTFUL_FUNCS = NESTFUL_ROOT / "data_v2" / "executable_functions"
NESTFUL_ICL = NESTFUL_SRC / "icl_examples.json"
NESTFUL_PROMPTS = NESTFUL_SRC / "PROMPTS.json"


def require_nestful() -> Path:
    if not NESTFUL_ROOT.is_dir():
        raise FileNotFoundError(
            f"NESTful checkout missing at {NESTFUL_ROOT}. "
            "Clone https://github.com/aaaallleen/NESTFUL into third_party/NESTFUL "
            "(IBM/NESTFUL was unavailable / 404)."
        )
    return NESTFUL_ROOT
