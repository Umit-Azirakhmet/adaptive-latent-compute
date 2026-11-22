"""Group-relative advantages (RQ2.1 §4 steps 4–5).

A_j = (R_j − mean(R_group)) / (std(R_group) + eps). Groups whose G rewards are all
identical carry no signal and are dropped (the % dropped is logged).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Dict, List, Sequence, Tuple


def group_advantages(rewards: Sequence[float], group_ids: Sequence[str], *, eps: float = 1e-6,
                     std: str = "unbiased", drop_zero_var: bool = True,
                     tol: float = 1e-9) -> Tuple[List[float], List[bool], Dict[str, float]]:
    """Return ``(advantages, keep_mask, stats)`` aligned with ``rewards``."""
    if len(rewards) != len(group_ids):
        raise ValueError("rewards and group_ids must align")
    groups: "OrderedDict[str, List[int]]" = OrderedDict()
    for i, g in enumerate(group_ids):
        groups.setdefault(str(g), []).append(i)
    adv = [0.0] * len(rewards)
    keep = [True] * len(rewards)
    n_zero = 0
    for idx in groups.values():
        r = [float(rewards[i]) for i in idx]
        mu = sum(r) / len(r)
        zero_var = (max(r) - min(r)) <= tol
        if zero_var:
            n_zero += 1
        ddof = 1 if (std == "unbiased" and len(r) > 1) else 0
        var = sum((x - mu) ** 2 for x in r) / max(1, len(r) - ddof)
        sd = math.sqrt(var)
        for i, x in zip(idx, r):
            adv[i] = 0.0 if zero_var else (x - mu) / (sd + eps)
            if zero_var and drop_zero_var:
                keep[i] = False
    n_groups = len(groups)
    stats = {"n_groups": float(n_groups), "zero_var_groups": float(n_zero),
             "zero_var_frac": n_zero / n_groups if n_groups else 0.0,
             "episodes_kept": float(sum(keep))}
    return adv, keep, stats
