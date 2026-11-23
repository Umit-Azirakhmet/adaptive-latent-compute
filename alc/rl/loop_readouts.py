"""Per-loop readouts of the greedy validation turns (RQ2.2 §7; looped models only).

At each validation, every greedy val turn (state s, action a sampled from loop ``depth``) is
re-scored **teacher-forced** in one no-grad forward: the final norm + LM head read the hidden
state after every loop k. Logged as ``loop/<metric>`` in ``val_log.jsonl``, for GRPO and RLTT
runs alike (step 0 = the SFT baseline):

* ``agree_loop{k}``: fraction of turns where loop k's argmax reproduces the taken action at
  every action position (= spec §7 "loop agreement: loop k's argmax = loop 4's"; loop ``depth``
  is ≈ 1 by construction and acts as a sanity check). ``agree_tok_loop{k}``: per token.
* ``logp_loop{k}``: mean per-token log-prob of the taken action under loop k.
* ``acc_loop{k}`` (Sokoban): fraction of turns where loop k's argmax action, decoded and
  parsed like the env does, is on an optimal path (the solver's ``optimal_actions`` that the env
  stored in ``info``; the env's strict ``correct``). This is per-loop action accuracy.
  ``acc_loop{depth}`` ≈ ``per_turn_accuracy``.
* ``acc_lb_loop{k}`` (all envs): loop k agrees with the taken action AND the env judged that
  action correct. This is a lower bound on loop-k accuracy, used for NESTful, where checking an
  arbitrary call needs the live executor state.
* ``hdelta_loop{k}`` (k = 1..depth-1): mean ‖h^(k+1) − h^(k)‖ / ‖h^(k)‖ over action positions
  (loop-collapse check; h = the post-norm loop state that the next loop and the LM head read).

Teacher forcing means loop k's argmax at token i is conditioned on the taken tokens before i.
Free-running generation at depth k is measured separately in the post-RL depth sweep
(``experiments/rq2_2_ouro_grpo_rltt/scripts/eval_depths.py``). See DECISIONS.md D7.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from alc.interfaces.trainer import Episode, TurnSample
from alc.rl.scoring import micro_batches


def sokoban_action_correct(text: str, info: Dict[str, Any]) -> Optional[bool]:
    """Strict Sokoban correctness of ``text`` in the state described by a turn's ``info``."""
    opt = info.get("optimal_actions")
    if opt is None:
        return None
    from alc.sokoban.env import SokobanTask

    _, names = SokobanTask.parse(None, text)  # parse() does not use the env state
    return bool(names) and names[0] in opt


def action_checker(env: str) -> Optional[Callable[[str, Dict[str, Any]], Optional[bool]]]:
    return sokoban_action_correct if env == "sokoban" else None


@torch.no_grad()
def _readout_batch(engine: Any, turns: Sequence[TurnSample], depth: int) -> List[Dict[str, torch.Tensor]]:
    pad = getattr(engine.tokenizer, "pad_token_id", 0) or 0
    full = [list(t.prompt_ids) + list(t.action_ids) for t in turns]
    T = max(len(s) for s in full)
    ids = torch.full((len(full), T), int(pad), dtype=torch.long)
    mask = torch.zeros((len(full), T), dtype=torch.long)
    for i, s in enumerate(full):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    ids, mask = ids.to(engine.device), mask.to(engine.device)
    rows, pos, tgt = [], [], []
    for i, t in enumerate(turns):
        p = len(t.prompt_ids)
        for j in range(len(t.action_ids)):
            rows.append(i)
            pos.append(p + j - 1)
            tgt.append(int(t.action_ids[j]))
    rows_t = torch.tensor(rows, device=engine.device)
    pos_t = torch.tensor(pos, device=engine.device)
    tgt_t = torch.tensor(tgt, device=engine.device)
    head = engine._lm_head()
    with engine._depth_scope(depth) as used:
        hs = engine._final_hidden(ids, mask, used, True)
    lps, ams, hn = [], [], []
    for h in hs:
        x = h[rows_t, pos_t]
        logits = head(x).float()
        lps.append(logits.gather(-1, tgt_t[:, None]).squeeze(-1) - torch.logsumexp(logits, -1))
        ams.append(logits.argmax(-1))
        hn.append(x.float())
    deltas = [(hn[k + 1] - hn[k]).norm(dim=-1) / hn[k].norm(dim=-1).clamp_min(1e-6) for k in range(len(hn) - 1)]
    out, start = [], 0
    for t in turns:
        n = len(t.action_ids)
        sl = slice(start, start + n)
        out.append({"logp": torch.stack([x[sl] for x in lps]).cpu(), "argmax": torch.stack([x[sl] for x in ams]).cpu(),
                    "hdelta": (torch.stack([x[sl] for x in deltas]).cpu() if deltas else torch.zeros(0, n))})
        start += n
    return out


def loop_readouts(engine: Any, episodes: Sequence[Episode], *, depth: int, env: str, max_tokens: int,
                  max_seqs: int) -> Dict[str, float]:
    """Per-loop readout metrics over all non-empty turns of ``episodes`` (see module doc)."""
    t0 = time.time()
    turns = [t for e in episodes for t in e.turns if t.action_ids and t.prompt_ids is not None]
    if not turns:
        return {}
    check = action_checker(env)
    tok = engine.tokenizer
    d = depth
    agree = [0.0] * d
    agree_tok = [0.0] * d
    logp = [0.0] * d
    acc = [0.0] * d
    acc_lb = [0.0] * d
    n_acc = 0
    hdelta = [0.0] * max(0, d - 1)
    n_tok = 0
    lengths = [len(t.prompt_ids) + len(t.action_ids) for t in turns]
    for mb in micro_batches(lengths, max_tokens, max_seqs):
        res = _readout_batch(engine, [turns[i] for i in mb], d)
        for i, r in zip(mb, res):
            t = turns[i]
            taken = torch.tensor(t.action_ids)
            match = r["argmax"] == taken[None, :]  # [d, T]
            correct = bool(t.info.get("correct"))
            info_ok = check is not None and check(t.action_text, t.info) is not None
            if info_ok:
                n_acc += 1
            for k in range(d):
                full = bool(match[k].all())
                agree[k] += float(full)
                agree_tok[k] += float(match[k].sum())
                logp[k] += float(r["logp"][k].sum())
                acc_lb[k] += float(full and correct)
                if info_ok:
                    text = t.action_text if full else tok.decode(r["argmax"][k].tolist(), skip_special_tokens=True)
                    acc[k] += float(bool(check(text, t.info)))
            for k in range(d - 1):
                hdelta[k] += float(r["hdelta"][k].sum())
            n_tok += len(t.action_ids)
    n = len(turns)
    out: Dict[str, float] = {"loop/turns": float(n), "loop/tokens": float(n_tok)}
    for k in range(d):
        out[f"loop/agree_loop{k + 1}"] = agree[k] / n
        out[f"loop/agree_tok_loop{k + 1}"] = agree_tok[k] / n_tok
        out[f"loop/logp_loop{k + 1}"] = logp[k] / n_tok
        out[f"loop/acc_lb_loop{k + 1}"] = acc_lb[k] / n
        if n_acc:
            out[f"loop/acc_loop{k + 1}"] = acc[k] / n_acc
    for k in range(d - 1):
        out[f"loop/hdelta_loop{k + 1}"] = hdelta[k] / n_tok
    out["loop/readout_s"] = time.time() - t0
    return out
