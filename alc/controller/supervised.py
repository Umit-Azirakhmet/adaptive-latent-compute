"""Supervised depth baseline (RQ3 spec §5): the controller MLP trained with cross-entropy on oracle depths.

Targets: ``oracle_depth − 1``; ``none`` → depth 4 (spec) or dropped (``none_mode="drop"``, handoff §3.4 pitfall 3).
Early stopping on a held-out set of *instances*. A prior shift −β·d on the logits trades compute for accuracy
(:func:`penalty_grid`). Training data must be non-test labels (val split, DECISIONS R4).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from alc.controller.policy import DepthPolicyNet


def targets(labels: Sequence[Dict[str, Any]], none_mode: str = "as4") -> Tuple[List[int], np.ndarray]:
    """``(kept_indices, y)`` with y in 0..3."""
    if none_mode not in ("as4", "drop"):
        raise ValueError(none_mode)
    keep, y = [], []
    for i, l in enumerate(labels):
        od = l["oracle_depth"]
        if od == "none":
            if none_mode == "drop":
                continue
            od = 4
        keep.append(i)
        y.append(int(od) - 1)
    return keep, np.array(y, np.int64)


def _ce(net: DepthPolicyNet, X: torch.Tensor, y: torch.Tensor, w: Optional[torch.Tensor]) -> torch.Tensor:
    z = net(X, torch.ones(len(X)), torch.zeros(len(X), dtype=torch.long))
    return nn.functional.cross_entropy(z, y, weight=w)


def train_supervised(X: np.ndarray, y: np.ndarray, X_es: np.ndarray, y_es: np.ndarray, *, seed: int = 0,
                     lr: float = 1e-3, weight_decay: float = 1e-4, epochs: int = 300, batch_size: int = 256,
                     patience: int = 20, class_weight: bool = False, hidden_size: Optional[int] = None,
                     log=None) -> Tuple[DepthPolicyNet, Dict[str, Any]]:
    """Adam + CE; keeps the epoch with the lowest early-stopping CE. Returns ``(net, history)``."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = DepthPolicyNet(hidden_size=hidden_size or X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    Xe, ye = torch.tensor(X_es, dtype=torch.float32), torch.tensor(y_es)
    w = None
    if class_weight:
        cnt = np.bincount(y, minlength=4).astype(float)
        w = torch.tensor(np.where(cnt > 0, len(y) / (4 * np.maximum(cnt, 1)), 0.0), dtype=torch.float32)
    best, best_state, bad = math.inf, None, 0
    hist: Dict[str, Any] = {"train_ce": [], "es_ce": [], "es_acc": []}
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(Xt))
        tot = 0.0
        for k in range(0, len(perm), batch_size):
            b = torch.as_tensor(perm[k:k + batch_size])
            loss = _ce(net, Xt[b], yt[b], w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        net.eval()
        with torch.no_grad():
            es = float(_ce(net, Xe, ye, w))
            acc = float((net(Xe, torch.ones(len(Xe)), torch.zeros(len(Xe), dtype=torch.long)).argmax(-1) == ye)
                        .float().mean())
        hist["train_ce"].append(tot / len(Xt))
        hist["es_ce"].append(es)
        hist["es_acc"].append(acc)
        if log:
            log(f"epoch {ep}: train {tot / len(Xt):.4f}  es {es:.4f}  es_acc {acc:.3f}")
        if es < best - 1e-5:
            best, bad = es, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
            hist["best_epoch"] = ep
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    hist["best_es_ce"] = best
    return net, hist


@torch.no_grad()
def penalty_grid(net: DepthPolicyNet, X: np.ndarray, correct_at_depth: np.ndarray,
                 betas: Sequence[float]) -> List[Dict[str, float]]:
    """For each β: mean chosen depth, mean depth/4 and accuracy (``correct_at_depth[i, d−1]``) on ``X``."""
    z = net(torch.tensor(X, dtype=torch.float32), torch.ones(len(X)), torch.zeros(len(X), dtype=torch.long))
    out = []
    for b in betas:
        d = (z - float(b) * torch.arange(1, 5, dtype=torch.float32)).argmax(-1).numpy()
        out.append({"beta": float(b), "mean_depth": float(d.mean() + 1), "C_state": float((d.mean() + 1) / 4),
                    "accuracy": float(correct_at_depth[np.arange(len(d)), d].mean()),
                    **{f"frac_d{k + 1}": float((d == k).mean()) for k in range(4)}})
    return out
