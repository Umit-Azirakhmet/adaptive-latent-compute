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
    """Stacked controller inputs of every turn: ``(pooled, budget, role, depth_idx, episode_idx)``.

    Turns whose depth was forced (RQ4 budget soft cap: ``meta['forced']``) are skipped: the controller did not choose them.
    """
    pooled, budget, role, a, ep = [], [], [], [], []
    for j, e in enumerate(episodes):
        for t in e.turns:
            if t.meta.get("forced"):
                continue
            if "x_pooled" not in t.meta:
                raise ValueError("turn has no stored controller input (collect with store_features=True)")
            pooled.append(t.meta["x_pooled"])
            budget.append(t.meta.get("x_budget", 1.0))
            role.append(t.meta.get("x_role", 0))
            a.append(int(t.depth) - 1)
            ep.append(j)
    if not pooled:
        raise ValueError("no trainable turns (every turn was forced by the budget cap)")
    return (torch.tensor(np.stack(pooled), dtype=torch.float32), torch.tensor(budget, dtype=torch.float32),
            torch.tensor(role, dtype=torch.long), torch.tensor(a, dtype=torch.long), torch.tensor(ep, dtype=torch.long))


def sokoban_turn_rewards(ep: Episode, values: Optional[Dict[str, float]] = None) -> List[float]:
    """Per-turn split of :class:`alc.rl.rewards.SokobanReward` (same values): move / invalid / box deltas on their
    turn, +solved on the last turn. Sums to the episode's R_task (checked by :func:`turn_rtg_advantages`)."""
    from alc.rl.rewards import SOKOBAN_DEFAULTS

    v = {**SOKOBAN_DEFAULTS, **(values or {})}
    out = []
    for k, t in enumerate(ep.turns):
        info = t.info
        if not info.get("valid"):
            r = v["invalid"]
        else:
            r = v["move"]
            delta = int(info.get("boxes_on_target_after", 0)) - int(info.get("boxes_on_target_before", 0))
            r += v["box_on_target"] * delta if delta > 0 else v["box_off_target"] * (-delta)
        if k == len(ep.turns) - 1 and info.get("success"):
            r += v["solved"]
        out.append(float(r))
    return out


def turn_rtg_advantages(episodes: Sequence[Episode], group_ids: Sequence[str], lam: float, *, eps: float = 1e-6,
                        turn_rewards=sokoban_turn_rewards, scale: str = "turn") -> Tuple[List[List[float]], Dict[str, float]]:
    """Per-turn credit (DECISIONS R17): G_t = Σ_{k≥t} (r_k − λ·c_k), with c_k = d_k·n_k / (4·Σ_j n_j) (so G_0 =
    R_task − λ·C_compute = the episode reward). A_t = (G_t − mean) / (std + eps) over the group's episodes that reached
    turn t; 0 when fewer than 2 reached it or their G_t are identical.

    ``scale="turn"`` divides by the std of G_t at that turn (R17; collapsed in the rerun: at late turns only failing
    episodes remain and their G_t differ almost only by compute cost, so tiny cost gaps became unit advantages).
    ``scale="episode"`` divides every turn of a group by the std of the group's episode rewards G_0 (R18), so a
    turn's advantage stays proportional to how much its return-to-go actually differs."""
    G: List[List[float]] = []
    for e in episodes:
        r = turn_rewards(e)
        if abs(sum(r) - float(e.meta.get("R_task", sum(r)))) > 1e-6:
            raise ValueError(f"per-turn rewards sum to {sum(r)}, episode R_task is {e.meta.get('R_task')}")
        n = [int(t.meta.get("generated_tokens", 0)) for t in e.turns]
        tot = max(1, sum(n))
        c = [lam * t.depth * nk / (4 * tot) for t, nk in zip(e.turns, n)]
        g, acc = [], 0.0
        for k in range(len(r) - 1, -1, -1):
            acc += r[k] - c[k]
            g.append(acc)
        G.append(g[::-1])
    adv = [[0.0] * len(g) for g in G]
    groups: Dict[str, List[int]] = {}
    for j, gid in enumerate(group_ids):
        groups.setdefault(str(gid), []).append(j)
    if scale not in ("turn", "episode"):
        raise ValueError(scale)
    group_sd = {g: (float(np.std([G[j][0] for j in idx], ddof=1)) if len(idx) > 1 else 0.0)
                for g, idx in groups.items()}
    n_cells = n_zero = 0
    for idx in groups.values():
        T = max(len(G[j]) for j in idx)
        for t in range(T):
            js = [j for j in idx if len(G[j]) > t]
            if len(js) < 2:
                continue
            n_cells += 1
            v = np.array([G[j][t] for j in js])
            if v.max() - v.min() <= 1e-9:
                n_zero += 1
                continue
            mu = v.mean()
            sd = v.std(ddof=1) if scale == "turn" else group_sd[str(group_ids[js[0]])]
            if sd <= 1e-12:
                n_zero += 1
                continue
            for j, x in zip(js, v):
                adv[j][t] = float((x - mu) / (sd + eps))
    return adv, {"turn_cells": float(n_cells), "turn_zero_var_frac": n_zero / n_cells if n_cells else 0.0,
                 "turns_with_credit": float(sum(1 for a in adv for x in a if x != 0.0))}


def reinforce_turn_loss(net: DepthPolicyNet, episodes: Sequence[Episode], turn_adv: Sequence[Sequence[float]],
                        eta: float) -> Tuple[torch.Tensor, Dict[str, float]]:
    """− mean over credited turns of A_t · log π(d_t | x_t) − η · mean entropy."""
    dev = net.fc1.weight.device
    pooled, budget, role, a, ep = (x.to(dev) for x in turn_inputs(episodes))
    logp_all = torch.log_softmax(net(pooled, budget, role), -1)
    logp = logp_all.gather(-1, a[:, None]).squeeze(-1)
    ent = -(logp_all.exp() * logp_all).sum(-1)
    A = torch.tensor([x for row in turn_adv for x in row], dtype=torch.float32, device=dev)
    if A.shape[0] != logp.shape[0]:
        raise ValueError("turn advantages must align with the episodes' turns")
    mask = A != 0
    pg = -(A[mask] * logp[mask]).sum() / max(1, int(mask.sum())) if int(mask.sum()) else logp.sum() * 0.0
    loss = pg - float(eta) * ent.mean()
    probs = logp_all.exp().mean(0).detach().cpu().tolist()
    return loss, {"loss": float(loss), "pg_loss": float(pg), "entropy": float(ent.mean()), "eta": float(eta),
                  "episodes_kept": float(len({int(e) for e, m in zip(ep.tolist(), mask.tolist()) if m})),
                  **{f"pi_mean_d{k + 1}": p for k, p in enumerate(probs)}}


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
        if "val/success" in m and self.step > 0:  # the untrained step-0 policy is never "best"
            m["val/score"] = float(m["val/success"]) - float(self.cfg["lam"]) * float(m["val/C_compute"])
            best = self._best_score()
            if best is None or m["val/score"] > best + 1e-12:
                m["val/new_best"] = True
                self.save("best")
        self._append("val_log.jsonl", m)
        return m

    def _best_score(self) -> Optional[float]:
        rows = [json.loads(l) for l in (self.out / "val_log.jsonl").read_text().splitlines()
                if l.strip()] if (self.out / "val_log.jsonl").exists() else []
        sc = [r["val/score"] for r in rows if "val/score" in r]
        return max(sc) if sc else None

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
            eta = eta_at(self.step, total, float(c.get("eta0", 0.01)), float(c.get("eta_decay_until", 1.0)))
            if c.get("advantage", "episode") == "turn_rtg":
                tadv, tst = turn_rtg_advantages(eps, gids, float(c["lam"]), eps=float(c.get("adv_eps", 1e-6)),
                                                scale=str(c.get("turn_adv_scale", "turn")))
                st = {**st, **tst}
                loss, lm = reinforce_turn_loss(self.net, eps, tadv, eta)
            else:
                loss, lm = reinforce_loss(self.net, eps, adv, keep, eta)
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
