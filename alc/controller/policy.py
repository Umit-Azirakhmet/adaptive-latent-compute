"""Controller network π_ϕ(d | x_t) (RQ3 spec §3) and its depth rule.

x_t = [LayerNorm(pooled loop-1 state) (2048), remaining budget b_t (1), role embedding (16)] → Linear(2065→256)
→ ReLU → Linear(256→4). Role ids: 0 single (RQ3), 1 planner, 2 executor, 3 validator (RQ4 fills rows 1-3).
About 0.53M parameters. The backbone is frozen; only ϕ is trained.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn

from alc.controller.baselines import DepthChoice, TurnBatch

ROLES = {"single": 0, "planner": 1, "executor": 2, "validator": 3}


class DepthPolicyNet(nn.Module):
    def __init__(self, hidden_size: int = 2048, n_roles: int = 4, role_dim: int = 16, width: int = 256,
                 n_depths: int = 4) -> None:
        super().__init__()
        self.config = {"hidden_size": hidden_size, "n_roles": n_roles, "role_dim": role_dim, "width": width,
                       "n_depths": n_depths}
        self.norm = nn.LayerNorm(hidden_size)
        self.role = nn.Embedding(n_roles, role_dim)
        self.fc1 = nn.Linear(hidden_size + 1 + role_dim, width)
        self.fc2 = nn.Linear(width, n_depths)

    @property
    def in_dim(self) -> int:
        return self.fc1.in_features

    def forward(self, pooled: torch.Tensor, budget: torch.Tensor, role: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.norm(pooled), budget.reshape(-1, 1).to(pooled.dtype), self.role(role.long())], -1)
        return self.fc2(torch.relu(self.fc1(x)))

    def logits_from_arrays(self, pooled: np.ndarray, budget: np.ndarray, role: np.ndarray) -> torch.Tensor:
        dev = self.fc1.weight.device
        return self(torch.as_tensor(pooled, dtype=torch.float32, device=dev),
                    torch.as_tensor(budget, dtype=torch.float32, device=dev),
                    torch.as_tensor(role, dtype=torch.long, device=dev))


class ControllerRule:
    """Depth rule from a :class:`DepthPolicyNet`.

    ``mode``: ``argmax`` (eval) or ``sample`` (training / stochastic eval). ``depth_penalty`` β shifts the
    logits by −β·d (prior shift used to trade compute for the supervised MLP; 0 = off).
    """

    needs_features = True
    reuse_ok = True  # reads only the pooled state: loop 1 can be shared with generation (alc.controller.reuse)

    def __init__(self, net: DepthPolicyNet, mode: str = "argmax", name: str = "controller",
                 depth_penalty: float = 0.0, seed: Optional[int] = None) -> None:
        if mode not in ("argmax", "sample"):
            raise ValueError(mode)
        self.net, self.mode, self.name, self.depth_penalty = net, mode, name, float(depth_penalty)
        self.gen = torch.Generator().manual_seed(seed) if seed is not None else None

    @torch.no_grad()
    def choose(self, batch: TurnBatch) -> DepthChoice:
        if batch.features is None:
            raise ValueError("controller needs loop-1 features")
        logits = self.net.logits_from_arrays(batch.features.pooled, batch.budget, batch.role).float().cpu()
        if self.depth_penalty:
            logits = logits - self.depth_penalty * torch.arange(1, logits.shape[-1] + 1, dtype=torch.float32)
        logp = torch.log_softmax(logits, -1)
        if self.mode == "argmax":
            a = logp.argmax(-1)
        else:
            a = torch.multinomial(logp.exp(), 1, generator=self.gen).squeeze(-1)
        return DepthChoice(depths=(a + 1).numpy().astype(np.int64),
                           logp=logp.gather(-1, a[:, None]).squeeze(-1).numpy(), probs=logp.exp().numpy())


def save_controller(path: Path, net: DepthPolicyNet, meta: Optional[Dict[str, Any]] = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"config": net.config, "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                "meta": meta or {}, "format": "alc-depth-controller-v1"}, tmp)
    tmp.replace(path)  # atomic: a crash mid-save never leaves a corrupt checkpoint
    return path


def load_controller(path: Path, device: str = "cpu") -> Tuple[DepthPolicyNet, Dict[str, Any]]:
    ck = torch.load(Path(path), map_location=device, weights_only=False)
    if ck.get("format") != "alc-depth-controller-v1":
        raise ValueError(f"{path} is not a depth-controller checkpoint")
    net = DepthPolicyNet(**ck["config"]).to(device)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, ck.get("meta", {})


def extend_roles(net: DepthPolicyNet, n_roles: int, init_from: int = 0) -> DepthPolicyNet:
    """Copy of ``net`` with ``n_roles`` role rows; new rows start as row ``init_from`` (RQ4 hand-off)."""
    cfg = {**net.config, "n_roles": n_roles}
    new = DepthPolicyNet(**cfg)
    sd = net.state_dict()
    w = sd["role.weight"]
    nw = new.role.weight.data
    nw[: min(len(w), n_roles)] = w[:n_roles]
    for r in range(len(w), n_roles):
        nw[r] = w[init_from]
    sd["role.weight"] = nw
    new.load_state_dict(sd)
    return new
