"""LoRA SFT warm-up (01_common_setup §7). Same code, data, order and config for both models.

* LoRA r=16, α=32, dropout 0.05 on attention + MLP projections
  (q/k/v/o/gate/up/down); 1 epoch; AdamW lr 1e-4, cosine with 3% warmup; bf16 base
  weights, fp32 adapters; gradient checkpointing.
* Loss: token-mean cross-entropy over **action tokens only** (prompt and prefill masked).
* Ouro: trained at fixed depth 4 with the gate off. Logits come from the final loop's
  hidden state through the LM head (``OuroEngine._final_hidden``); HF's ``labels=`` path
  is never used because it mixes all loops by the exit-gate distribution. LoRA sits on
  the shared block, so it is reused in every loop.
* Steps are counted in **examples** (batch = 16 examples), so both models take exactly
  the same optimizer steps over the same example order regardless of tokenizer.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from alc.sft.data import SFTExample

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class SFTConfig:
    model: str = "ouro"                    # ouro | qwen
    depth: int = 4                         # Ouro training depth (gate off)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: List[str] = field(default_factory=lambda: list(LORA_TARGETS))
    epochs: int = 1
    lr: float = 1e-4
    lr_schedule: str = "cosine"
    warmup_ratio: float = 0.03
    batch_size: int = 16                   # examples per optimizer step
    micro_batch_size: int = 4             # max sequences per micro-batch
    micro_batch_tokens: int = 16384       # max padded tokens (B x T) per micro-batch
    max_seq_len: int = 4096
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    seed: int = 0
    gradient_checkpointing: bool = True
    dtype: str = "bfloat16"
    max_steps: Optional[int] = None        # dry runs


@dataclass
class Tokenized:
    id: str
    input_ids: List[int]
    n_prompt: int
    n_action: int
    env: str


def tokenize_examples(engine: Any, examples: Sequence[SFTExample]) -> List[Tokenized]:
    out = []
    for ex in examples:
        p = engine.encode_prompt(ex.context())
        a = engine.encode_action(ex.action)
        out.append(Tokenized(ex.id, p + a, len(p), len(a), ex.env))
    return out


def render_with_mask(engine: Any, ex: SFTExample) -> str:
    """Human-readable view of one example: prompt (masked) + ⟦action⟧ (trained)."""
    p = engine.encode_prompt(ex.context())
    a = engine.encode_action(ex.action)
    return engine.tokenizer.decode(p) + "⟦LOSS→" + engine.tokenizer.decode(a) + "⟧"


def lr_at(step: int, total: int, cfg: SFTConfig) -> float:
    warm = max(1, int(round(cfg.warmup_ratio * total)))
    if step < warm:
        return cfg.lr * (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def build_engine(cfg: SFTConfig, device: Optional[str] = None):
    dtype = getattr(torch, cfg.dtype)
    if cfg.model == "ouro":
        from alc.ouro.inference import OuroEngine

        return OuroEngine(depth=cfg.depth, device=device, dtype=dtype, name="ouro_sft")
    from alc.qwen.inference import QwenEngine

    return QwenEngine(device=device, dtype=dtype, name="qwen_sft")


def attach_lora(engine: Any, cfg: SFTConfig) -> Any:
    from peft import LoraConfig, get_peft_model

    lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=list(cfg.lora_targets), bias="none", task_type="CAUSAL_LM")
    base = engine.model
    if cfg.gradient_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.config.use_cache = False
    engine.model = get_peft_model(base, lcfg)
    return lcfg


def _micro_loss(engine: Any, batch: Sequence[Tokenized], depth: int) -> Tuple[torch.Tensor, int]:
    """Sum of CE over action tokens in ``batch`` (right-padded) and the token count."""
    T = max(len(b.input_ids) for b in batch)
    pad = engine.tokenizer.pad_token_id
    ids = torch.full((len(batch), T), pad, dtype=torch.long)
    mask = torch.zeros((len(batch), T), dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, : len(b.input_ids)] = torch.tensor(b.input_ids)
        mask[i, : len(b.input_ids)] = 1
    ids, mask = ids.to(engine.device), mask.to(engine.device)
    h = engine._final_hidden(ids, mask, depth, per_loop=False)[-1]
    rows, pos, tgt = [], [], []
    for i, b in enumerate(batch):
        for t in range(b.n_prompt, b.n_prompt + b.n_action):
            rows.append(i)
            pos.append(t - 1)
            tgt.append(b.input_ids[t])
    rows_t = torch.tensor(rows, device=engine.device)
    pos_t = torch.tensor(pos, device=engine.device)
    logits = engine._lm_head()(h[rows_t, pos_t]).float()
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor(tgt, device=engine.device), reduction="sum")
    return loss, len(tgt)


def micro_batches(batch: Sequence[Tokenized], cfg: SFTConfig) -> List[List[Tokenized]]:
    """Group one optimizer step's examples into micro-batches by length (less padding).

    The step's loss is the token-mean over *all* its action tokens, so how examples are
    grouped into micro-batches does not change the update (up to float rounding); the
    step's example set and the step order are untouched.
    """
    out: List[List[Tokenized]] = []
    cur: List[Tokenized] = []
    for b in sorted(batch, key=lambda x: len(x.input_ids)):
        longest = max([len(x.input_ids) for x in cur] + [len(b.input_ids)])
        if cur and (len(cur) + 1 > cfg.micro_batch_size * 4 or longest * (len(cur) + 1) > cfg.micro_batch_tokens):
            out.append(cur)
            cur = []
        cur.append(b)
    if cur:
        out.append(cur)
    return out


def train(
    engine: Any,
    data: Sequence[Tokenized],
    cfg: SFTConfig,
    *,
    log_path: Optional[Path] = None,
    log_every: int = 1,
) -> Dict[str, Any]:
    """Run SFT over ``data`` in the given order. Returns summary (losses, time)."""
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    params = [p for p in engine.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))
    steps_per_epoch = math.ceil(len(data) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    if cfg.max_steps:
        total_sched = total
        total = min(total, cfg.max_steps)
    else:
        total_sched = total
    engine.model.train()
    log_f = open(log_path, "w", encoding="utf-8") if log_path else None
    losses: List[float] = []
    t0 = time.time()
    step = 0
    tokens_seen = 0
    for _epoch in range(cfg.epochs):
        for s in range(steps_per_epoch):
            if step >= total:
                break
            batch = data[s * cfg.batch_size : (s + 1) * cfg.batch_size]
            n_tok = sum(b.n_action for b in batch)
            lr = lr_at(step, total_sched, cfg)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for mb in micro_batches(batch, cfg):
                l, _ = _micro_loss(engine, mb, cfg.depth)
                (l / n_tok).backward()
                loss_sum += float(l.detach())
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip))
            opt.step()
            loss = loss_sum / n_tok
            losses.append(loss)
            tokens_seen += sum(len(b.input_ids) for b in batch)
            rec = {"step": step + 1, "total_steps": total, "loss": loss, "lr": lr, "grad_norm": gnorm,
                   "action_tokens": n_tok, "tokens": tokens_seen, "elapsed_s": time.time() - t0,
                   "envs": {e: sum(b.env == e for b in batch) for e in ("sokoban", "nestful")}}
            if log_f:
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
            if (step + 1) % log_every == 0 or step + 1 == total:
                print(f"step {step + 1}/{total} loss {loss:.4f} lr {lr:.2e} gnorm {gnorm:.2f} "
                      f"t {time.time() - t0:.0f}s", flush=True)
            step += 1
    if log_f:
        log_f.close()
    engine.model.eval()
    tail = losses[-max(1, min(50, len(losses))):]
    return {"steps": step, "train_time_s": time.time() - t0, "final_loss": losses[-1] if losses else None,
            "final_loss_mean_last50": sum(tail) / len(tail) if tail else None, "tokens_seen": tokens_seen}


def git_commit(root: Path) -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True,
                           text=True).stdout.strip()
    return r.stdout.strip() + ("-dirty" if dirty else "")


def save_adapter(engine: Any, out_dir: Path, card: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    engine.model.save_pretrained(str(out_dir))
    (out_dir / "ALC_CARD.json").write_text(json.dumps(card, indent=2, default=str))
    subprocess.run(["chmod", "-R", "g+rX", str(out_dir.parent)], check=False)
