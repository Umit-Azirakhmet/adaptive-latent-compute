"""Batch-aware realized exit loops for Ouro's exit gate (DECISIONS R5).

``OuroEngine._exit_hook`` records the realized loop of batch row 0 only, so batched gate runs would log
the wrong ``C_compute``. :class:`RealizedLoops` registers its own forward hook on the Ouro core and, at
every forward (prefill + each decode step), records each row's exit loop at the last position with the
selection rule of ``OuroForCausalLM.forward`` (first loop whose cumulative exit PDF ≥ threshold, else the
last loop). With left padding the last position is a real token for every row. Row ``r``'s ``k``-th
generated token comes from forward ``k``, so :meth:`per_row` cuts each row at its generated length.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import torch

from alc.ouro.inference import exit_pdf_from_gates


class RealizedLoops:
    def __init__(self, engine: Any, threshold: Optional[float] = None) -> None:
        self.engine = engine
        self.threshold = threshold
        self.steps: List[torch.Tensor] = []
        self._h = None

    def __enter__(self) -> "RealizedLoops":
        self.steps = []
        self._h = self.engine._core().register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._h is not None:
            self._h.remove()
            self._h = None

    def _hook(self, module: Any, args: Any, out: Any) -> None:
        if not isinstance(out, tuple) or len(out) < 3 or not out[2]:
            return
        thr = float(self.threshold if self.threshold is not None else self.engine._causal().early_exit_threshold)
        with torch.no_grad():
            pdf = exit_pdf_from_gates([g[:, -1] for g in out[2]])  # [B, loops]
            cum = torch.cumsum(pdf, -1)
            hit = cum >= thr
            step = torch.argmax(hit.float(), -1)
            step[~hit.any(-1)] = pdf.shape[-1] - 1
        self.steps.append((step + 1).cpu())

    def per_row(self, lengths: Sequence[int]) -> List[List[int]]:
        if not self.steps:
            return [[] for _ in lengths]
        m = torch.stack(self.steps, 1)  # [B, n_forwards]
        return [m[r, : int(n)].tolist() for r, n in enumerate(lengths)]
