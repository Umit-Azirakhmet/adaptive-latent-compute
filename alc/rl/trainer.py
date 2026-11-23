"""Model-agnostic GRPO trainer (RQ2.1 §4; shared with RQ2.2 — RLTT only swaps the loss).

Per step::

    1. sample B tasks from the curriculum
    2. run G full episodes per task with the current policy (temperature 1.0)
    3. episode rewards R_j (alc.rl.rewards; every component logged)
    4. A_j = (R_j − mean(R_group)) / (std(R_group) + 1e-6)
    5. drop zero-variance groups (logged as zero_var_frac)
    6. every action token of episode j gets A_j
    7. loss = clipped PG on action tokens + β·KL(π || π_ref = SFT), token-mean over the step
    8. AdamW update of the LoRA weights

Outputs (``<outputs>/<study>/<run_id>/``): ``train_log.jsonl`` (one row per step),
``val_log.jsonl`` (greedy validation every ``val_every`` steps, step 0 = SFT baseline),
``rollouts.jsonl`` (every training episode, compact), ``config.json``, ``summary.json``.
Checkpoints: ``<ckpt_root>/<run_id>_steps/step_XXXX`` and the final adapter at
``<ckpt_root>/<run_id>`` (loadable with ``load_policy``; root: ``alc.paths.rl_checkpoint_root``).
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from alc.interfaces.trainer import Episode, RolloutBatch, Trainer
from alc.rl.advantages import group_advantages
from alc.rl.config import GRPOConfig
from alc.rl.curriculum import Curriculum, make_curriculum
from alc.rl.losses import get_loss
from alc.rl.metrics import episode_summary
from alc.rl.policy_setup import load_rl_weights, save_checkpoint, trainable_parameters
from alc.rl.rewards import make_reward_fn
from alc.rl.rollout import EnvPool, collect_episodes, episode_to_json, make_env_factory
from alc.rl.scoring import adapter_disabled, micro_batches, score_all


def lr_at(step: int, cfg: GRPOConfig) -> float:
    if cfg.warmup_steps and step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if cfg.lr_schedule == "constant":
        return cfg.lr
    if cfg.lr_schedule == "cosine":
        prog = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")


def val_instances(env: str, spec: Dict[str, Any]) -> List[Tuple[Any, str]]:
    """Fixed validation instances (first N of the frozen val split per difficulty)."""
    from alc.splits import nestful_ids, sokoban_seeds

    n = spec.get("n_per_difficulty")
    if env == "sokoban":
        diffs = spec.get("difficulties") or ["easy", "medium", "hard"]
        return [(s, d) for d in diffs for s in sokoban_seeds("val", d)[: n or None]]
    diffs = spec.get("difficulties") or ["2", "3", "4+"]
    return [(i, d) for d in diffs for i in nestful_ids("val", d)[: n or None]]


class GRPOTrainer(Trainer):
    def __init__(self, policy: Any, cfg: GRPOConfig, *, out_dir: Path, ckpt_root: Path,
                 curriculum: Optional[Curriculum] = None, reward_fn: Any = None, loss_fn: Any = None,
                 env_factory: Any = None, val_set: Optional[Sequence[Tuple[Any, str]]] = None,
                 logger: Any = None) -> None:
        env_factory = env_factory or make_env_factory(cfg.env)
        reward_fn = reward_fn or make_reward_fn(cfg.env, cfg.rewards)
        loss_fn = loss_fn or get_loss(cfg.loss, clip_eps=cfg.clip_eps, kl_beta=cfg.kl_beta,
                                      kl_estimator=cfg.kl_estimator, temperature=cfg.temperature,
                                      depth=cfg.depth if policy.supports_depth else None, **cfg.loss_kwargs)
        super().__init__(policy, env_factory, reward_fn, loss_fn, cfg.to_dict())
        self.cfg = cfg
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_root = Path(ckpt_root)
        self.curriculum = curriculum or make_curriculum(cfg.env, cfg.curriculum, cfg.steps, cfg.seed)
        self.val_set = list(val_set) if val_set is not None else val_instances(cfg.env, cfg.val)
        self.pool = EnvPool(env_factory)
        self.val_pool = EnvPool(env_factory)
        self.params = trainable_parameters(policy)
        if not self.params:
            raise ValueError("policy has no trainable parameters")
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, betas=tuple(cfg.adam_betas),
                                     weight_decay=cfg.weight_decay)
        b = cfg.batched_generation
        self.batched = (policy.family != "ouro") if b == "auto" else bool(b)
        self.depth = cfg.depth if policy.supports_depth else None
        self.step = 0
        self.episodes_seen = 0
        self.wandb = logger
        self.t_start = time.time()

    # ------------------------------------------------------------------ rollouts
    def rollout(self, instances: Sequence[Tuple[Any, str]], *, greedy: bool = False,
                group_ids: Optional[Sequence[str]] = None, pool: Optional[EnvPool] = None) -> List[Episode]:
        self.policy.model.eval()  # generation with KV cache (checkpointing only matters in train mode)
        return collect_episodes(
            self.policy, pool or self.pool, instances, group_ids=group_ids, reward_fn=self.reward_fn,
            temperature=self.cfg.temperature, top_p=self.cfg.top_p, top_k=self.cfg.top_k, greedy=greedy,
            depth=self.depth, batch_size=self.cfg.rollout_batch_size, batched=self.batched,
            max_turns=self.cfg.max_turns, max_new_tokens=self.cfg.max_new_tokens,
            max_batch_tokens=self.cfg.rollout_batch_tokens)

    def evaluate(self, instances: Optional[Sequence[Tuple[Any, str]]] = None) -> Dict[str, float]:
        """Greedy validation on fixed instances."""
        t0 = time.time()
        eps = self.rollout(instances or self.val_set, greedy=True, pool=self.val_pool)
        out = episode_summary(eps)
        out["val_time_s"] = time.time() - t0
        if self.depth and getattr(self.cfg, "val_loop_readouts", True):  # looped model: per-loop readouts
            from alc.rl.loop_readouts import loop_readouts

            self.policy.model.eval()
            out.update(loop_readouts(self.policy, eps, depth=self.depth, env=self.cfg.env,
                                     max_tokens=self.cfg.micro_batch_tokens, max_seqs=self.cfg.micro_batch_size))
        return out

    # ------------------------------------------------------------------ scoring
    def _score_reference_and_old(self, turns: List[Any]) -> None:
        seqs = [(t.prompt_ids, t.action_ids) for t in turns]
        kw = dict(max_tokens=self.cfg.micro_batch_tokens, max_seqs=self.cfg.micro_batch_size, depth=self.depth,
                  temperature=self.cfg.temperature)
        self.policy.model.eval()
        if self.cfg.kl_beta:
            with adapter_disabled(self.policy):
                refs = score_all(self.policy, seqs, **kw)
            for t, r in zip(turns, refs):
                t.ref_logprobs = r
        multi_update = self.cfg.ppo_epochs * self.cfg.num_minibatches > 1
        if multi_update:
            per_loop = bool(getattr(self.loss_fn, "per_loop", False))  # RLTT: one ratio per loop
            olds = score_all(self.policy, seqs, per_loop=per_loop, **kw)
            for t, o in zip(turns, olds):
                if per_loop:
                    t.old_logprobs_per_loop = o
                    t.old_logprobs = o[-1]
                else:
                    t.old_logprobs = o
        # else: fully on-policy single update -> ratio is exactly 1 (old = detached current)

    # ------------------------------------------------------------------ update
    def _probe_due(self) -> bool:
        every = int(getattr(self.cfg, "grad_probe_every", 0) or 0)
        return bool(every) and hasattr(self.loss_fn, "capture_loop_terms") and self.step % every == 0

    def _grad_probe(self, n_tok_step: int, n_tok_mb: int, mb_metrics: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """Per-loop gradient norms of the loss's captured loop terms (RLTT, spec §7).

        Differentiates each weighted loop term (and the KL term) separately w.r.t. the LoRA
        parameters on this micro-batch, before the normal backward (graph retained), so the
        update itself is unchanged. Norms are rescaled to a per-token mean over this
        micro-batch (× n_tok_step / n_tok_mb) so they are comparable across steps.
        ``gradcos_loop{k}``: cosine between loop k's gradient and the summed policy gradient.
        ``weight_probe_loop{k}``: mean loop weight over the probed micro-batch's own tokens (``mb_metrics``), the
        population the gradient shares refer to (``weight_loop{k}`` averages the whole step).
        """
        terms = list(getattr(self.loss_fn, "loop_terms", []) or [])
        kl = getattr(self.loss_fn, "kl_term", None)
        if not terms:
            return {}
        scale = n_tok_step / max(1, n_tok_mb)
        flat: List[torch.Tensor] = []
        out: Dict[str, float] = {}
        for term in terms + ([kl] if kl is not None else []):
            gs = torch.autograd.grad(term, self.params, retain_graph=True, allow_unused=True)
            flat.append(torch.cat([(g if g is not None else torch.zeros_like(p)).float().reshape(-1)
                                   for g, p in zip(gs, self.params)]) * scale)
        pg = torch.stack(flat[:len(terms)]).sum(0)
        norms = [float(f.norm()) for f in flat[:len(terms)]]
        tot = sum(norms) or 1.0
        for k, (f, nk) in enumerate(zip(flat, norms), start=1):
            out[f"gradnorm_loop{k}"] = nk
            out[f"gradfrac_loop{k}"] = nk / tot
            out[f"gradcos_loop{k}"] = float(torch.nn.functional.cosine_similarity(f, pg, dim=0))
        out["gradnorm_pg_probe"] = float(pg.norm())
        if kl is not None:
            out["gradnorm_kl_probe"] = float(flat[-1].norm())
        out["probe_tokens"] = float(n_tok_mb)
        for k in range(1, len(terms) + 1):
            w = (mb_metrics or {}).get(f"weight_loop{k}_sum")
            if w is not None and n_tok_mb:
                out[f"weight_probe_loop{k}"] = w / n_tok_mb
        return out

    def _update(self, eps: List[Episode], advs: List[float]) -> Dict[str, float]:
        cfg = self.cfg
        agg: Dict[str, float] = {}
        gnorms: List[float] = []
        rng = random.Random(f"minibatch-{cfg.seed}-{self.step}")
        probe: Dict[str, float] = {}
        do_probe = self._probe_due()  # one random micro-batch of the first minibatch
        for _epoch in range(cfg.ppo_epochs):
            order = list(range(len(eps)))
            rng.shuffle(order)
            nmb = max(1, min(cfg.num_minibatches, len(order)))
            for k in range(nmb):
                idx = order[k::nmb]
                items = [(eps[i], advs[i], t) for i in idx for t in eps[i].turns]
                n_tok = sum(len(t.action_ids) for _, _, t in items)
                if n_tok == 0:
                    continue
                self.policy.model.train()
                self.opt.zero_grad(set_to_none=True)
                lengths = [len(t.prompt_ids) + len(t.action_ids) for _, _, t in items]
                mbs = micro_batches(lengths, cfg.micro_batch_tokens, cfg.micro_batch_size)
                # micro_batches sorts by length, so always probing mbs[0] would only ever see the shortest
                # turns: probe a random one (own RNG, so the update's RNG stream is untouched)
                probe_i = random.Random(f"probe-{cfg.seed}-{self.step}").randrange(len(mbs)) if do_probe else -1
                for mb_i, mb in enumerate(mbs):
                    shards = [Episode(instance_id=items[i][0].instance_id, turns=[items[i][2]],
                                      reward=items[i][0].reward, group_id=items[i][0].group_id) for i in mb]
                    batch = RolloutBatch(shards, advantages=[items[i][1] for i in mb],
                                         meta={"token_normalizer": n_tok})
                    probing = mb_i == probe_i
                    if probing:
                        self.loss_fn.capture_loop_terms = True
                    try:
                        loss, m = self.loss_fn(self.policy, batch)
                        if probing:
                            t_p = time.time()
                            probe = self._grad_probe(n_tok, int(m.get("n_tokens", 0)), m)
                            probe["probe_s"] = time.time() - t_p
                    finally:
                        if probing:
                            self.loss_fn.capture_loop_terms = False
                            self.loss_fn.loop_terms, self.loss_fn.kl_term = [], None
                    loss.backward()
                    for key, v in m.items():
                        agg[key] = max(agg.get(key, 0.0), v) if key.endswith("_max") else agg.get(key, 0.0) + v
                do_probe = False  # at most one micro-batch per step
                gnorms.append(float(torch.nn.utils.clip_grad_norm_(self.params, cfg.grad_clip)))
                for g in self.opt.param_groups:
                    g["lr"] = lr_at(self.step, cfg)
                self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.policy.model.eval()
        n = agg.get("n_tokens", 0.0) or 1.0
        out = {k.replace("_sum", ""): v / n for k, v in agg.items() if k.endswith("_sum")}
        out.update({k: v for k, v in agg.items() if not k.endswith("_sum")})
        out["grad_norm"] = sum(gnorms) / len(gnorms) if gnorms else 0.0
        out["grad_norm_max"] = max(gnorms) if gnorms else 0.0
        out["optimizer_steps"] = float(len(gnorms))
        out["clip_frac"] = out.pop("clip", 0.0)
        out["ratio_mean"] = out.pop("ratio", 1.0)
        out["entropy"] = out.get("entropy", 0.0)
        out["kl"] = out.get("kl", 0.0)
        out.update(probe)
        return out

    # ------------------------------------------------------------------ one step
    def train_step(self) -> Dict[str, Any]:
        cfg = self.cfg
        t0 = time.time()
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        tasks = self.curriculum.sample(self.step, cfg.tasks_per_step)
        instances = [inst for inst in tasks for _ in range(cfg.group_size)]
        gids = [f"{self.step}-{g}" for g in range(len(tasks)) for _ in range(cfg.group_size)]
        eps = self.rollout(instances, group_ids=gids)
        t_roll = time.time() - t0
        mem_roll = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.0
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        self.episodes_seen += len(eps)
        advs, keep, gstats = group_advantages([e.reward for e in eps], gids, eps=cfg.adv_eps, std=cfg.adv_std,
                                              drop_zero_var=cfg.drop_zero_var_groups)
        # Empty actions (instant EOS) can't be scored: the update uses shallow copies without
        # them, while logging below still sees every turn that was played.
        kept = [(Episode(e.instance_id, [t for t in e.turns if t.action_ids], e.reward, e.success, e.group_id,
                         e.reward_components, e.meta), a) for e, a, k in zip(eps, advs, keep) if k]
        kept = [(e, a) for e, a in kept if e.turns]
        t1 = time.time()
        upd: Dict[str, float] = {}
        if kept:
            self._score_reference_and_old([t for e, _ in kept for t in e.turns])
            upd = self._update([e for e, _ in kept], [a for _, a in kept])
        t_upd = time.time() - t1
        rec: Dict[str, Any] = {
            "step": self.step + 1, "episodes_seen": self.episodes_seen, "lr": lr_at(self.step, cfg),
            "phase": self.curriculum.phase_index(self.step), "mix": self.curriculum.mix(self.step),
            **{f"train/{k}": v for k, v in episode_summary(eps).items()},
            **{f"grpo/{k}": v for k, v in gstats.items()},
            **{f"update/{k}": v for k, v in upd.items()},
            "action_tokens": sum(len(t.action_ids) for e, _ in kept for t in e.turns),
            "rollout_s": t_roll, "update_s": t_upd, "step_s": time.time() - t0,
            "elapsed_h": (time.time() - self.t_start) / 3600,
            "gpu_mem_peak_gb": max(mem_roll, (torch.cuda.max_memory_allocated() / 2 ** 30) if cuda else 0.0),
            "gpu_mem_rollout_gb": mem_roll,
            "gpu_mem_update_gb": (torch.cuda.max_memory_allocated() / 2 ** 30) if cuda else 0.0,
        }
        if cfg.keep_rollouts:
            with open(self.out_dir / "rollouts.jsonl", "a", encoding="utf-8") as f:
                for e, a, k in zip(eps, advs, keep):
                    f.write(json.dumps(episode_to_json(e, step=self.step + 1, advantage=a, kept=k), default=str) + "\n")
        self.step += 1
        return rec

    # ------------------------------------------------------------------ loop
    def _log(self, name: str, rec: Dict[str, Any]) -> None:
        with open(self.out_dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        if self.wandb is not None:
            prefix = "val/" if name.startswith("val") else ""
            self.wandb.log({(prefix + k if prefix and "/" not in k else k): v for k, v in rec.items()
                            if isinstance(v, (int, float))}, step=int(rec.get("step", self.step)))

    def _validate(self) -> Dict[str, Any]:
        v = self.evaluate()
        rec = {"step": self.step, "episodes_seen": self.episodes_seen, **v}
        self._log("val_log.jsonl", rec)
        print(f"[val] step {self.step} success {v.get('success_rate', float('nan')):.3f} "
              f"valid {v.get('valid_format_rate', float('nan')):.3f} reward {v.get('reward_mean', float('nan')):.3f}",
              flush=True)
        return rec

    def save(self, final: bool = False) -> Path:
        cfg = self.cfg
        d = self.ckpt_root / cfg.run_id if final else self.ckpt_root / f"{cfg.run_id}_steps" / f"step_{self.step:04d}"
        return save_checkpoint(self.policy, d, cfg, step=self.step, optimizer=self.opt,
                               trainer_state={"episodes_seen": self.episodes_seen})

    def resume(self, ckpt_dir: Path) -> None:
        load_rl_weights(self.policy, ckpt_dir)
        st = torch.load(Path(ckpt_dir) / "trainer_state.pt", map_location="cpu", weights_only=False)
        self.opt.load_state_dict(st["optimizer"])
        self.step = int(st["step"])
        self.episodes_seen = int(st.get("episodes_seen", self.step * self.cfg.episodes_per_step))
        random.setstate(st["python_rng"])
        torch.set_rng_state(st["torch_rng"])
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        for name in ("train_log.jsonl", "val_log.jsonl", "rollouts.jsonl"):  # drop rows past the checkpoint
            f = self.out_dir / name
            if f.exists():
                rows = [l for l in f.read_text().splitlines() if l.strip()]
                keep = [l for l in rows if int(json.loads(l).get("step") or 0) <= self.step]
                f.write_text("".join(l + "\n" for l in keep))
        print(f"resumed from {ckpt_dir} at step {self.step}", flush=True)

    def train(self) -> Dict[str, Any]:
        cfg = self.cfg
        if self.step == 0:  # a resumed run keeps the RNG state restored by resume()
            torch.manual_seed(cfg.seed)
            random.seed(cfg.seed)
        (self.out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2, default=str))
        val_hist: List[Dict[str, Any]] = []
        if cfg.val_at_start and self.step == 0 and cfg.val_every:
            val_hist.append(self._validate())
        while self.step < cfg.steps:
            rec = self.train_step()
            self._log("train_log.jsonl", rec)
            print(f"step {rec['step']}/{cfg.steps} R {rec.get('train/reward_mean', 0):.3f} "
                  f"succ {rec.get('train/success_rate', 0):.3f} zv {rec['grpo/zero_var_frac']:.2f} "
                  f"H {rec.get('update/entropy', 0):.3f} KL {rec.get('update/kl', 0):.4f} "
                  f"gn {rec.get('update/grad_norm', 0):.2f} t {rec['step_s']:.0f}s", flush=True)
            if cfg.val_every and (self.step % cfg.val_every == 0 or self.step == cfg.steps):
                val_hist.append(self._validate())
            if cfg.save_every and self.step % cfg.save_every == 0 and self.step < cfg.steps:
                self.save()
        final_dir = self.save(final=True)
        summary = {"run_id": cfg.run_id, "steps": self.step, "episodes_seen": self.episodes_seen,
                   "rollout_budget": cfg.rollout_budget, "wall_clock_h": (time.time() - self.t_start) / 3600,
                   "gpu": getattr(self.policy, "gpu", None), "checkpoint": str(final_dir),
                   "val_first": val_hist[0] if val_hist else None, "val_last": val_hist[-1] if val_hist else None}
        if cfg.gate == "g2" and len(val_hist) >= 2:
            s0 = val_hist[0].get("success_rate", 0.0)
            s1 = val_hist[-1].get("success_rate", 0.0)
            summary["g2"] = {"val_success_sft": s0, "val_success_final": s1, "delta": s1 - s0,
                             "pass_hint": bool(s1 > s0), "note": "G2 also needs a clearly rising train reward; "
                                                                 "inspect train_log.jsonl / the learning curve"}
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        return summary
