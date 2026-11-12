"""Shared pytest fixtures. GPU tests are marked ``gpu`` and skipped without CUDA."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # pragma: no cover
        return False


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a CUDA GPU and the local base models")


def pytest_collection_modifyitems(config, items):
    if _cuda() and not os.environ.get("ALC_SKIP_GPU_TESTS"):
        return
    skip = pytest.mark.skip(reason="no CUDA GPU (or ALC_SKIP_GPU_TESTS set)")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
