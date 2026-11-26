"""GRPO-style REINFORCE on depth choices only (RQ3 spec §4).

    R_j = R_task(τ_j) − λ · C_compute(τ_j)
    A_j = (R_j − mean_group) / (std_group + 1e-6)          (alc.rl.advantages.group_advantages; zero-variance groups dropped)
    loss = − mean_j [ A_j · Σ_t log π_ϕ(d_t | x_t) ] − η · mean_t entropy(π_ϕ(· | x_t))

The backbone θ is frozen and decodes greedily (DECISIONS R3); log π is recomputed with gradient from the
controller inputs stored per turn at rollout time (``TurnSample.meta['x_pooled']``), so the rollout needs no graph.
η decays linearly from ``eta0`` to 0 by ``eta_decay_until`` × total steps. Adam on ϕ only.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from alc.controller.policy import ControllerRule, DepthPolicyNet, load_controller, save_controller
from alc.interfaces.trainer import Episode
from alc.rl.advantages import group_advantages


def eta_at(step: int, total_steps: int, eta0: float = 0.01, decay_until: float = 1.0) -> float:
    end = max(1.0, decay_until * total_steps)
    return float(eta0) * max(0.0, 1.0 - step / end)


def turn_inputs(episodes: Sequence[Episode]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stacked controller inputs of every turn: ``(pooled, budget, role, depth_idx, episode_idx)``."""
    pooled, budget, role, a, ep = [], [], [], [], []
    for j, e in enumerate(episodes):
        for t in e.turns:
            if "x_pooled" not in t.meta:
                raise ValueError("turn has no stored controller input (collect with store_features=True)")
            pooled.append(t.meta["x_pooled"])
            budget.append(t.meta.get("x_budget", 1.0))
            role.append(t.meta.get("x_role", 0))
            a.append(int(t.depth) - 1)
            ep.append(j)
    return (torch.tensor(np.stack(pooled), dtype=torch.float32), torch.tensor(budget, dtype=torch.float32),
            torch.tensor(role, dtype=torch.long), torch.tensor(a, dtype=torch.long), torch.tensor(ep, dtype=torch.long))


def reinforce_loss(net: DepthPolicyNet, episodes: Sequence[Episode], advantages: Sequence[float],
                   keep: Sequence[bool], eta: float) -> Tuple[torch.Tensor, Dict[str, float]]:
    dev = net.fc1.weight.device
    pooled, budget, role, a, ep = (x.to(dev) for x in turn_inputs(episodes))
    logits = net(pooled, budget, role)
    logp_all = torch.log_softmax(logits, -1)
    logp = logp_all.gather(-1, a[:, None]).squeeze(-1)
    ent = -(logp_all.exp() * logp_all).sum(-1)
    A = torch.tensor([float(x) for x in advantages], dtype=torch.float32, device=dev)
    K = torch.tensor([bool(x) for x in keep], dtype=torch.bool, device=dev)
    per_ep = torch.zeros(len(episodes), device=dev).index_add(0, ep, logp)  # Σ_t log π(d_t | x_t)
    n_keep = int(K.sum())
    pg = -(A[K] * per_ep[K]).sum() / max(1, n_keep) if n_keep else per_ep.sum() * 0.0
    loss = pg - float(eta) * ent.mean()
    probs = logp_all.exp().mean(0).detach().cpu().tolist()
    return loss, {"loss": float(loss), "pg_loss": float(pg), "entropy": float(ent.mean()), "eta": float(eta),
                  "episodes_kept": float(n_keep), **{f"pi_mean_d{k + 1}": p for k, p in enumerate(probs)}}


def step_metrics(episodes: Sequence[Episode], prefix: str = "") -> Dict[str, float]:
    n = max(1, len(episodes))
    depths = [t.depth for e in episodes for t in e.turns]
    cnt = Counter(depths)
    m: Dict[str, float] = {
        "success": sum(e.success for e in episodes) / n, "reward": float(np.mean([e.reward for e in episodes])),
        "reward_std": float(np.std([e.reward for e in episodes])),
        "R_task": float(np.mean([e.meta.get("R_task", 0.0) for e in episodes])),
        "C_compute": float(np.mean([e.meta["C_compute"] or 0.0 for e in episodes])),
        "flops_total": float(np.mean([e.meta["flops_total"] for e in episodes])),
        "flops_ctrl": float(np.mean([e.meta["flops_ctrl"] for e in episodes])),
        "turns": float(np.mean([len(e.turns) for e in episodes])),
        "mean_depth": float(np.mean(depths)) if depths else 0.0,
        **{f"frac_d{d}": cnt.get(d, 0) / max(1, len(depths)) for d in (1, 2, 3, 4)},
    }
    for k in range(5):
        ds = [e.turns[k].depth for e in episodes if len(e.turns) > k]
        if ds:
            m[f"depth_t{k}"] = float(np.mean(ds))
    tt: Dict[str, List[int]] = {}
    for e in episodes:
        for t in e.turns:
            tt.setdefault(str(t.info.get("turn_type")), []).append(t.depth)
    for k, v in tt.items():
        m[f"depth_{k}"] = float(np.mean(v))
    return {f"{prefix}{k}": v for k, v in m.items()}


class ControllerTrainer:
    """Online controller training. ``collect(rule, instances, group_ids) -> episodes`` is injected (GPU rollouts in
    production, a fake env in tests)."""

    def __init__(self, cfg: Dict[str, Any], collect: Callable[..., List[Episode]], sample_instances: Callable[[int, int], List[Any]],
                 out_dir: Path, *, hidden_size: int = 2048, val_instances: Optional[List[Any]] = None,
                 log: Callable[..., None] = print) -> None:
        self.cfg, self.collect, self.sample_instances = cfg, collect, sample_instances
        self.out = Path(out_dir)
        self.val_instances = val_instances or []
        self.log = log
        torch.manual_seed(int(cfg.get("seed", 0)))
        if cfg.get("init"):
            self.net, _ = load_controller(Path(cfg["init"]))
            self.net.train()
        else:
            self.net = DepthPolicyNet(hidden_size=hidden_size)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(cfg.get("lr", 1e-4)))
        self.step = 0

    # ------------------------------------------------------------------ checkpoints
    def ckpt_dir(self) -> Path:
        return self.out / "ckpt"

    def save(self, tag: str) -> Path:
        p = save_controller(self.ckpt_dir() / f"{tag}.pt", self.net,
                            {"name": self.cfg.get("run_id", "rl"), "step": self.step, "lam": self.cfg["lam"],
                             "env": self.cfg.get("env"), "config": self.cfg})
        tmp = self.ckpt_dir() / f"{tag}.opt.pt.tmp"
        torch.save({"opt": self.opt.state_dict(), "step": self.step}, tmp)
        tmp.replace(self.ckpt_dir() / f"{tag}.opt.pt")
        return p

    def try_resume(self) -> bool:
        last = self.ckpt_dir() / "last.pt"
        if not last.exists():
            return False
        net, meta = load_controller(last)
        self.net.load_state_dict(net.state_dict())
        self.step = int(meta["step"])
        op = self.ckpt_dir() / "last.opt.pt"
        st = torch.load(op, weights_only=False) if op.exists() else None
        if st is not None and int(st["step"]) == self.step:
            self.opt.load_state_dict(st["opt"])
        else:  # crash between the two saves: keep the weights, restart Adam moments
            self.log(f"optimizer state missing or from another step; fresh Adam at step {self.step}")
        for name in ("train_log.jsonl", "rollouts.jsonl", "val_log.jsonl"):  # drop rows of steps that are re-run
            f = self.out / name
            if f.exists():
                rows = [l for l in f.read_text().splitlines() if l.strip()]
                keep = [l for l in rows if (json.loads(l).get("step") or 0) <= self.step]
                f.write_text("".join(l + "\n" for l in keep))
        self.log(f"resumed from step {self.step}")
        return True

    def _append(self, name: str, row: Dict[str, Any]) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        with open(self.out / name, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    # ------------------------------------------------------------------ loop
    def validate(self) -> Dict[str, float]:
        if not self.val_instances:
            return {}
        self.net.eval()
        m: Dict[str, Any] = {"step": self.step}
        modes = self.cfg.get("val_modes", ["argmax", "sample"])
        for mode in modes:  # argmax and sampled depths (spec §3 step 4: report both)
            pre = "val/" if mode == "argmax" else "val_s/"
            rule = ControllerRule(self.net, mode, seed=int(self.cfg.get("seed", 0)) * 7919 + 17)  # fixed val seed
            eps = self.collect(rule, self.val_instances, None)
            m.update(step_metrics(eps, pre))
            for d in sorted({str(e.meta.get("difficulty")) for e in eps}):
                sub = [e for e in eps if str(e.meta.get("difficulty")) == d]
                m[f"{pre}success_{d}"] = sum(e.success for e in sub) / len(sub)
                m[f"{pre}C_compute_{d}"] = float(np.mean([e.meta["C_compute"] or 0 for e in sub]))
        self.net.train()
        self._append("val_log.jsonl", m)
        return m

    def train(self) -> Path:
        c = self.cfg
        total = int(c["steps"])
        B, G = int(c.get("tasks_per_step", 16)), int(c.get("group_size", 8))
        val_every, save_every = int(c.get("val_every", 10)), int(c.get("save_every", 10))
        self.try_resume()
        if self.step == 0 and c.get("val_at_start", True):
            self.log({k: round(v, 4) for k, v in self.validate().items() if isinstance(v, float)})
        while self.step < total:
            t0 = time.time()
            tasks = self.sample_instances(self.step, B)
            inst = [x for x in tasks for _ in range(G)]
            gids = [f"{self.step}-{i}" for i in range(B) for _ in range(G)]
            rule = ControllerRule(self.net, "sample", seed=int(c.get("seed", 0)) * 100003 + self.step)
            self.net.eval()
            eps = self.collect(rule, inst, gids)
            self.net.train()
            t_roll = time.time() - t0
            adv, keep, st = group_advantages([e.reward for e in eps], gids, eps=float(c.get("adv_eps", 1e-6)))
            loss, lm = reinforce_loss(self.net, eps, adv, keep, eta_at(self.step, total, float(c.get("eta0", 0.01)),
                                                                       float(c.get("eta_decay_until", 1.0))))
            self.opt.zero_grad()
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(self.net.parameters(), float(c.get("grad_clip", 1.0))))
            self.opt.step()
            self.step += 1
            row = {"step": self.step, "lam": c["lam"], **step_metrics(eps), **lm, **st, "grad_norm": gn,
                   "t_rollout_s": t_roll, "t_step_s": time.time() - t0}
            self._append("train_log.jsonl", row)
            if c.get("keep_rollouts", True):
                from alc.controller.rollout import episode_record

                for e, a_, k_ in zip(eps, adv, keep):
                    self._append("rollouts.jsonl", episode_record(e, policy=c.get("run_id", "rl"), step=self.step,
                                                                  advantage=a_, kept=k_))
            self.log(f"step {self.step}/{total}  succ {row['success']:.3f}  R {row['reward']:.3f}  C {row['C_compute']:.3f}  "
                     f"depth {row['mean_depth']:.2f}  H {row['entropy']:.3f}  zero-var {st['zero_var_frac']:.2f}  "
                     f"{row['t_step_s']:.0f}s", flush=True)
            if self.step % save_every == 0 or self.step == total:
                self.save("last")
                self.save(f"step_{self.step:04d}")
            if self.step % val_every == 0 or self.step == total:
                self.log({k: round(v, 4) for k, v in self.validate().items() if isinstance(v, float)})
        final = self.save("final")
        return final
