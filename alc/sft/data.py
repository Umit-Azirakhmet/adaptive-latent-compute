"""SFT expert data builders (01_common_setup §7).

Every example is **one turn**: the exact §4.2 context the policy sees at inference
(messages + prefill, re-encoded every turn) and the target action (text after the
prefill, ending with the end-of-turn token). Loss is on the action tokens only.
Examples are stored model-agnostically (messages, not token ids), so Ouro and Qwen get
identical data in identical order.

* Sokoban: BFS-solver trajectories from train seeds (easy 50% / medium 35% / hard 15%).
  The expert picks uniformly among optimal moves (a fixed tie-break would teach a
  direction bias like the Task A "latching"). ~15% of trajectories contain one injected
  valid, non-optimal, non-deadlocking move; that turn is in the history but is **not** a
  training target, and the turn after it is a recovery example.
* NESTful: every train-split gold sequence replayed turn by turn with real executed
  outputs, then ``{"final_answer": gold}``. ~15% of sequences contain one injected wrong
  call (wrong argument) + its error / wrong output in the history before the correct call.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from alc.checker.sokoban import SokobanChecker
from alc.checker.sokoban_solver import ACTION_NAMES
from alc.interfaces.policy import Context

TURN_END = "<|im_end|>"


@dataclass
class SFTExample:
    id: str
    env: str                      # "sokoban" | "nestful"
    instance: str
    difficulty: str
    turn_idx: int
    turn_type: str
    messages: List[Dict[str, str]]
    prefill: str
    action: str                   # target text after the prefill (incl. TURN_END)
    recovery_episode: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)

    def context(self) -> Context:
        return Context(messages=self.messages, prefill=self.prefill)


# ------------------------------------------------------------------ Sokoban
def sokoban_episode_examples(seed: int, difficulty: str, rng: random.Random, inject: bool) -> List[SFTExample]:
    from alc.sokoban.env import SokobanTask

    env = SokobanTask()
    env.reset(seed, difficulty)
    checker = SokobanChecker()
    # inject at a random turn on the expert path (or the first later turn where a valid,
    # non-optimal, still-solvable move exists)
    mistake_from = rng.randrange(max(1, env.optimal_len)) if inject else None
    mistake_at = None
    out: List[SFTExample] = []
    while not env.done:
        t = env.turn
        ctx = env.context()
        tt = env.current_turn_type()
        if mistake_from is not None and mistake_at is None and t >= mistake_from:
            cands = checker.recovery_moves(env.solver, env.state, env.max_turns - (t + 1))
            if cands:
                mistake_at = t
                env.apply_action_name(ACTION_NAMES[rng.choice(cands)])
                continue
        opt = env.solver.optimal_actions(env.state)
        if not opt:
            break
        name = ACTION_NAMES[rng.choice(opt)]
        out.append(SFTExample(
            id=f"sokoban-{difficulty}-{seed}-t{t}", env="sokoban", instance=str(seed), difficulty=difficulty,
            turn_idx=t, turn_type=tt, messages=ctx.messages, prefill=ctx.prefill,
            action=f"{name}</answer>{TURN_END}", recovery_episode=mistake_at is not None,
            meta={"optimal_actions": [ACTION_NAMES[a] for a in opt]},
        ))
        env.apply_action_name(name)
    if not env.success:
        raise RuntimeError(f"expert failed on sokoban {difficulty} seed {seed}")
    env.close()
    for e in out:
        e.recovery_episode = mistake_at is not None
        if mistake_at is not None:
            e.meta["mistake_at"] = mistake_at
    return out


def build_sokoban(n_traj: int = 1000, mix: Dict[str, float] = None, recovery_frac: float = 0.15,
                  seed: int = 0) -> Tuple[List[SFTExample], Dict[str, Any]]:
    from alc.splits import iter_train_seeds

    mix = mix or {"easy": 0.50, "medium": 0.35, "hard": 0.15}
    rng = random.Random(seed)
    examples: List[SFTExample] = []
    stats: Dict[str, Any] = {"trajectories": {}, "recovery_trajectories": {}, "seeds": {}}
    for diff, frac in mix.items():
        n = round(n_traj * frac)
        seeds = list(iter_train_seeds(diff, n=n, shuffle_seed=seed))
        n_rec = round(n * recovery_frac)
        rec = set(rng.sample(range(n), n_rec))
        actual_rec = 0
        for i, s in enumerate(seeds):
            ex = sokoban_episode_examples(s, diff, rng, inject=i in rec)
            actual_rec += int(bool(ex) and ex[0].recovery_episode)
            examples.extend(ex)
        stats["trajectories"][diff] = len(seeds)
        stats["recovery_trajectories"][diff] = actual_rec
        stats["seeds"][diff] = seeds
    return examples, stats


# ------------------------------------------------------------------ NESTful
def _canon_call(call: Dict[str, Any]) -> Dict[str, Any]:
    """Key order of the system-prompt demos: name, arguments, label."""
    return {"name": call["name"], "arguments": call["arguments"], "label": call["label"]}


def nestful_episode_examples(sample, rng: random.Random, inject: bool, checker=None) -> List[SFTExample]:
    from alc.checker.nestful import NestfulChecker
    from alc.nestful.env import NestfulInteractiveTask
    from alc.nestful.replay import difficulty_bucket

    checker = checker or NestfulChecker()
    env = NestfulInteractiveTask({sample.sample_id: sample}, checker=checker)
    env.reset(sample.sample_id)
    n = len(sample.gold_output)
    mistake_at = rng.randrange(n) if inject else None
    injected = False
    out: List[SFTExample] = []
    while not env.done:
        st = env.state
        t = env.turn
        if mistake_at is not None and not injected and st.matched == mistake_at:
            bad = checker.wrong_call(st, rng)
            injected = True
            if bad is not None:
                env.step(json.dumps(_canon_call(bad)))
                continue
        exp = st.expected_action()
        act = exp if "final_answer" in exp else _canon_call(exp)
        ctx = env.context()
        out.append(SFTExample(
            id=f"nestful-{sample.sample_id}-t{t}", env="nestful", instance=sample.sample_id,
            difficulty=difficulty_bucket(n), turn_idx=t, turn_type=st.turn_type(), messages=ctx.messages,
            prefill="", action=json.dumps(act) + TURN_END, recovery_episode=False,
        ))
        _, _, _, info = env.step(json.dumps(act))
        if not info["correct"]:
            raise RuntimeError(f"gold replay mismatch on {sample.sample_id} turn {t}")
    if not env.success:
        raise RuntimeError(f"gold replay failed on {sample.sample_id}")
    rec = any(e.turn_type == "recovery" for e in out)
    for e in out:
        e.recovery_episode = rec
    return out


def build_nestful(recovery_frac: float = 0.15, seed: int = 0) -> Tuple[List[SFTExample], Dict[str, Any]]:
    from alc.checker.nestful import NestfulChecker
    from alc.splits import nestful_samples

    rng = random.Random(seed + 1)
    samples = nestful_samples("train")
    rec = set(rng.sample(range(len(samples)), round(len(samples) * recovery_frac)))
    checker = NestfulChecker()
    examples: List[SFTExample] = []
    n_rec = 0
    for i, s in enumerate(samples):
        ex = nestful_episode_examples(s, rng, inject=i in rec, checker=checker)
        n_rec += int(ex[0].recovery_episode) if ex else 0
        examples.extend(ex)
    return examples, {"sequences": len(samples), "recovery_sequences": n_rec}


# --------------------------------------------------------------- I/O + manifest
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: Iterable[SFTExample]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> List[SFTExample]:
    with open(path, "r", encoding="utf-8") as f:
        return [SFTExample(**json.loads(l)) for l in f if l.strip()]


def manifest_entry(path: Path, n: int) -> Dict[str, Any]:
    return {"path": str(path), "sha256": sha256_file(path), "count": n}


def shuffled_order(examples: List[SFTExample], seed: int = 0) -> List[str]:
    ids = [e.id for e in examples]
    random.Random(seed).shuffle(ids)
    return ids
