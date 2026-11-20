"""Qwen3-1.7B-Base policy engine with the same interface as OuroEngine.

Loaded from ``base_models.qwen`` in ``configs/common/paths.yaml`` (local, offline). Dense
model: ``depth`` is accepted everywhere and ignored (always 1 pass), ``per_loop`` log-probs
and ``first_loop_state`` are not supported. FLOPs use ``P_block`` = all decoder layers
+ final norm, ``d = 1`` (01_common_setup §8). C_compute is undefined (logged as ``None``).
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Iterator, List, Optional, Union

import torch

from alc.engine_base import HFPolicyEngine
from alc.interfaces.policy import ContextLike
from alc.paths import get_paths


class QwenEngine(HFPolicyEngine):
    family = "qwen"
    supports_depth = False
    d_max = 1

    def __init__(self, model_id: Optional[Union[str, Path]] = None, depth: int = 1, device: Optional[str] = None,
                 dtype: Optional[torch.dtype] = None, *, name: Optional[str] = None) -> None:
        model_id = model_id or get_paths().base_models["qwen"]
        super().__init__(model_id, device=device, dtype=dtype, trust_remote_code=False, name=name or "qwen_base")

    @contextlib.contextmanager
    def _depth_scope(self, depth: Optional[int]) -> Iterator[int]:
        yield 1  # depth ignored for dense models

    def _final_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, depth: int,
                      per_loop: bool) -> List[torch.Tensor]:
        inner = self.model
        while hasattr(inner, "get_base_model") and inner is not inner.get_base_model():
            inner = inner.get_base_model()
        out = inner.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return [out.last_hidden_state]

    def first_loop_state(self, context: ContextLike) -> torch.Tensor:
        raise NotImplementedError("first_loop_state is Ouro-only (dense models have no loops)")
