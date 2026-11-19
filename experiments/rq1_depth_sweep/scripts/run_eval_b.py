#!/usr/bin/env python3
"""RQ1 Evaluation B — per-turn accuracy on identical states (RQ1_depth_sweep.md §4).

Builds a model-independent state set (reference paths + §5 perturbations), then
asks each condition for one action and judges with the strict checker.

    # Build states once:
    python .../run_eval_b.py --build-states --out outputs/rq1_depth_sweep

    # Score one condition:
    python .../run_eval_b.py --policy ouro_sft --depth 2 --exit-threshold 1.0 \\
        --out outputs/rq1_depth_sweep

Helpers that rebuild prompts by replaying reference/perturbed history live in this file.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from alc.checker.nestful import NestfulChecker  # noqa: E402
from alc.checker.sokoban import SokobanChecker  # noqa: E402
from alc.checker.sokoban_solver import ACTION_NAMES, NAME_TO_ACTION, SokobanState  # noqa: E402
from alc.interfaces.policy import Context, GenerationConfig  # noqa: E402
from alc.models import load_policy  # noqa: E402
from alc.nestful.format_utils import parse_interactive_object  # noqa: E402
from alc.nestful.interactive import build_interactive_messages  # noqa: E402
from alc.paths import get_paths  # noqa: E402
from alc.sokoban.env import LEVELS, SokobanTask, ANSWER_PREFILL  # noqa: E402
from alc.sokoban.rollout import SIMPLE_SOKOBAN_INSTRUCTION, build_messages  # noqa: E402
from alc.splits import nestful_ids, nestful_samples, sokoban_seeds  # noqa: E402
from alc.turns.labeler import RECOVERY  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments/common_setup/scripts"))
from eval_g1 import bootstrap_ci  # noqa: E402

STUDY = "rq1_depth_sweep"
SOKOBAN_N = 300
RECOVERY_TARGET = 300
RECOVERY_SEED = 0
RESULTS = ROOT / "experiments/rq1_depth_sweep/results"


def prompt_hash(messages: List[Dict[str, str]], prefill: str = "") -> str:
    blob = json.dumps({"messages": messages, "prefill": prefill}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def position_bucket(turn_idx: int, ref_len: int) -> str:
    if ref_len <= 0:
        return "early"
    third = max(ref_len / 3.0, 1e-9)
    if turn_idx < third:
        return "early"
    if turn_idx < 2 * third:
        return "middle"
    return "late"


# --------------------------------------------------------------------------- Sokoban rebuild
def _sokoban_replay(seed: int, difficulty: str, actions: List[str]) -> Tuple[SokobanTask, List[Dict[str, str]], Any]:
    """Replay ``actions`` on a fresh episode; return (task, messages, check_state)."""
    from alc.checker.sokoban import SokobanCheckState

    task = SokobanTask()
    task.reset(seed, difficulty)
    for a in actions:
        task.apply_action_name(a)
    msgs = build_messages(
        SIMPLE_SOKOBAN_INSTRUCTION, task.obs, task.history, enable_think=False,
        actions_left=task.actions_left(),
    )
    ck = SokobanCheckState(task.solver, task.state, task.max_turns - task.turn)
    return task, msgs, ck


def build_sokoban_states(split: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    ck = SokobanChecker()
    out: List[Dict[str, Any]] = []
    recovery: List[Dict[str, Any]] = []
    for diff in ("easy", "medium", "hard"):
        seeds = sokoban_seeds(split, diff)[:SOKOBAN_N]
        if limit:
            seeds = seeds[:limit]
        for seed in seeds:
            inst = (seed, diff)
            ref = ck.reference_path(inst)
            ref_len = len(ref)
            # Reference states
            actions_so_far: List[str] = []
            for step in ref:
                task, msgs, _ = _sokoban_replay(seed, diff, actions_so_far)
                ph = prompt_hash(msgs, ANSWER_PREFILL)
                rec = {
                    "env": "sokoban",
                    "instance_id": f"sokoban-{diff}-{seed}",
                    "seed": seed,
                    "difficulty": diff,
                    "turn_idx": step.turn_idx,
                    "turn_type": step.turn_type,
                    "position": position_bucket(step.turn_idx, ref_len),
                    "kind": "reference",
                    "actions_before": list(actions_so_far),
                    "ref_len": ref_len,
                    "state_hash": ph,
                    "prompt_hash": ph,
                    "messages": msgs,
                    "prefill": ANSWER_PREFILL,
                    "checker": {
                        "player": list(step.state.player) if hasattr(step.state, "player") else list(task.state.player),
                        "boxes": [list(b) for b in sorted(task.state.boxes)],
                        "remaining_turns": task.max_turns - task.turn,
                    },
                }
                # step.state on reference is SokobanState (not CheckState)
                if hasattr(step.state, "player"):
                    rec["checker"]["player"] = list(step.state.player)
                    rec["checker"]["boxes"] = [list(b) for b in sorted(step.state.boxes)]
                out.append(rec)
                actions_so_far.append(step.action)
            # Perturbations (one per instance when possible)
            for ps in ck.perturbed_states(inst, n=1, seed=RECOVERY_SEED + int(seed) % 997):
                acts = [h.action for h in ps.history]  # includes mistake
                task, msgs, _ = _sokoban_replay(seed, diff, acts)
                ph = prompt_hash(msgs, ANSWER_PREFILL)
                recovery.append({
                    "env": "sokoban",
                    "instance_id": f"sokoban-{diff}-{seed}",
                    "seed": seed,
                    "difficulty": diff,
                    "turn_idx": ps.turn_idx,
                    "turn_type": RECOVERY,
                    "position": position_bucket(ps.turn_idx, ref_len),
                    "kind": "recovery",
                    "actions_before": acts,
                    "ref_len": ref_len,
                    "mistake": ps.mistake,
                    "state_hash": ph,
                    "prompt_hash": ph,
                    "messages": msgs,
                    "prefill": ANSWER_PREFILL,
                    "checker": {
                        "player": list(ps.state.state.player),
                        "boxes": [list(b) for b in sorted(ps.state.state.boxes)],
                        "remaining_turns": ps.state.remaining_turns,
                    },
                })
    # Top up recovery to ≥ RECOVERY_TARGET by taking more perturbations from early seeds
    if len(recovery) < RECOVERY_TARGET:
        for diff in ("easy", "medium", "hard"):
            if len(recovery) >= RECOVERY_TARGET:
                break
            seeds = sokoban_seeds(split, diff)[:SOKOBAN_N]
            for seed in seeds:
                if len(recovery) >= RECOVERY_TARGET:
                    break
                for n_try in (2, 3):
                    for ps in ck.perturbed_states((seed, diff), n=n_try, seed=RECOVERY_SEED + 17 * n_try + seed):
                        key = (seed, ps.turn_idx, json.dumps(ps.mistake, sort_keys=True))
                        if any((r["seed"], r["turn_idx"], json.dumps(r.get("mistake"), sort_keys=True)) == key
                               for r in recovery):
                            continue
                        ref_len = len(ck.reference_path((seed, diff)))
                        acts = [h.action for h in ps.history]
                        task, msgs, _ = _sokoban_replay(seed, diff, acts)
                        ph = prompt_hash(msgs, ANSWER_PREFILL)
                        recovery.append({
                            "env": "sokoban", "instance_id": f"sokoban-{diff}-{seed}", "seed": seed,
                            "difficulty": diff, "turn_idx": ps.turn_idx, "turn_type": RECOVERY,
                            "position": position_bucket(ps.turn_idx, ref_len), "kind": "recovery",
                            "actions_before": acts, "ref_len": ref_len, "mistake": ps.mistake,
                            "state_hash": ph, "prompt_hash": ph, "messages": msgs, "prefill": ANSWER_PREFILL,
                            "checker": {"player": list(ps.state.state.player),
                                        "boxes": [list(b) for b in sorted(ps.state.state.boxes)],
                                        "remaining_turns": ps.state.remaining_turns},
                        })
                        if len(recovery) >= RECOVERY_TARGET:
                            break
                    if len(recovery) >= RECOVERY_TARGET:
                        break
    out.extend(recovery)
    return out


# --------------------------------------------------------------------------- NESTful rebuild
def _nestful_context_from_state(sample, history: List[Dict[str, Any]]) -> Tuple[List[Dict[str, str]], str]:
    msgs = build_interactive_messages(sample, history)
    return msgs, prompt_hash(msgs, "")


def build_nestful_states(split: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    ck = NestfulChecker()
    out: List[Dict[str, Any]] = []
    recovery: List[Dict[str, Any]] = []
    samples = nestful_samples(split)
    if limit:
        samples = samples[:limit]
    for smp in samples:
        if not ck.gold(smp).ok:
            continue
        ref = ck.reference_path(smp)
        ref_len = max(len(ref) - 1, 1)  # exclude terminal? keep all decision points
        for step in ref:
            st = step.state
            msgs, ph = _nestful_context_from_state(smp, st.history)
            out.append({
                "env": "nestful",
                "instance_id": smp.sample_id,
                "difficulty": __import__("alc.nestful.replay", fromlist=["difficulty_bucket"]).difficulty_bucket(
                    len(smp.gold_output)),
                "turn_idx": step.turn_idx,
                "turn_type": step.turn_type,
                "position": position_bucket(step.turn_idx, len(ref)),
                "kind": "reference",
                "matched": st.matched,
                "history": copy.deepcopy(st.history),
                "var_map": copy.deepcopy(st.var_map),
                "results": copy.deepcopy(st.results),
                "ref_len": len(ref),
                "state_hash": ph,
                "prompt_hash": ph,
                "messages": msgs,
                "prefill": "",
                "expected": step.action,
            })
        for ps in ck.perturbed_states(smp, n=1, seed=RECOVERY_SEED + hash(smp.sample_id) % 10_000):
            st = ps.state
            msgs, ph = _nestful_context_from_state(smp, st.history)
            recovery.append({
                "env": "nestful",
                "instance_id": smp.sample_id,
                "difficulty": __import__("alc.nestful.replay", fromlist=["difficulty_bucket"]).difficulty_bucket(
                    len(smp.gold_output)),
                "turn_idx": ps.turn_idx,
                "turn_type": RECOVERY,
                "position": position_bucket(ps.turn_idx, len(ref)),
                "kind": "recovery",
                "matched": st.matched,
                "history": copy.deepcopy(st.history),
                "var_map": copy.deepcopy(st.var_map),
                "results": copy.deepcopy(st.results),
                "mistake": ps.mistake,
                "ref_len": len(ref),
                "state_hash": ph,
                "prompt_hash": ph,
                "messages": msgs,
                "prefill": "",
                "expected": st.expected_action(),
            })
    # Top up recovery
    if len(recovery) < RECOVERY_TARGET:
        for smp in samples:
            if len(recovery) >= RECOVERY_TARGET:
                break
            for n_try in (2, 3, 4):
                for ps in ck.perturbed_states(smp, n=n_try, seed=RECOVERY_SEED + 31 * n_try + hash(smp.sample_id) % 999):
                    key = (smp.sample_id, ps.turn_idx, json.dumps(ps.mistake, sort_keys=True, default=str))
                    if any((r["instance_id"], r["turn_idx"],
                            json.dumps(r.get("mistake"), sort_keys=True, default=str)) == key for r in recovery):
                        continue
                    st = ps.state
                    msgs, ph = _nestful_context_from_state(smp, st.history)
                    recovery.append({
                        "env": "nestful", "instance_id": smp.sample_id,
                        "difficulty": __import__("alc.nestful.replay", fromlist=["difficulty_bucket"]).difficulty_bucket(
                            len(smp.gold_output)),
                        "turn_idx": ps.turn_idx, "turn_type": RECOVERY,
                        "position": position_bucket(ps.turn_idx, len(ck.reference_path(smp))),
                        "kind": "recovery", "matched": st.matched,
                        "history": copy.deepcopy(st.history), "var_map": copy.deepcopy(st.var_map),
                        "results": copy.deepcopy(st.results), "mistake": ps.mistake,
                        "ref_len": len(ck.reference_path(smp)), "state_hash": ph, "prompt_hash": ph,
                        "messages": msgs, "prefill": "", "expected": st.expected_action(),
                    })
                    if len(recovery) >= RECOVERY_TARGET:
                        break
                if len(recovery) >= RECOVERY_TARGET:
                    break
    out.extend(recovery)
    return out


def build_all_states(out_path: Path, split: str = "test", limit: Optional[int] = None) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    states = build_sokoban_states(split, limit=limit) + build_nestful_states(split, limit=limit)
    with open(out_path, "w", encoding="utf-8") as f:
        for s in states:
            # Drop bulky messages from disk? Plan says full context messages — keep them.
            f.write(json.dumps(s, default=str) + "\n")
    n_rec = {"sokoban": 0, "nestful": 0}
    for s in states:
        if s["kind"] == "recovery":
            n_rec[s["env"]] = n_rec.get(s["env"], 0) + 1
    print(f"wrote {len(states)} states → {out_path} (recovery sokoban={n_rec['sokoban']}, nestful={n_rec['nestful']})")
    return out_path


def load_states(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def rebuild_context(state: Dict[str, Any], *, verify: bool = False) -> Context:
    """Use saved messages (built by replaying history at state-build time).

    Set ``verify=True`` to re-replay and assert the prompt hash (slow; for tests).
    """
    if verify or "messages" not in state:
        if state["env"] == "sokoban":
            _, msgs, _ = _sokoban_replay(state["seed"], state["difficulty"], state["actions_before"])
            ph = prompt_hash(msgs, ANSWER_PREFILL)
            if ph != state["prompt_hash"]:
                raise AssertionError(f"sokoban prompt hash mismatch {state['instance_id']} t={state['turn_idx']}")
            return Context(messages=msgs, prefill=ANSWER_PREFILL, obs_text=msgs[-1]["content"])
        from alc.splits import _all_nestful
        smp = _all_nestful()[state["instance_id"]]
        msgs, ph = _nestful_context_from_state(smp, state["history"])
        if ph != state["prompt_hash"]:
            raise AssertionError(f"nestful prompt hash mismatch {state['instance_id']} t={state['turn_idx']}")
        return Context(messages=msgs, obs_text=msgs[-1]["content"])
    msgs = state["messages"]
    prefill = state.get("prefill") or (ANSWER_PREFILL if state["env"] == "sokoban" else "")
    ph = prompt_hash(msgs, prefill)
    if ph != state["prompt_hash"]:
        raise AssertionError(f"saved messages hash mismatch {state['instance_id']} t={state['turn_idx']}")
    return Context(messages=msgs, prefill=prefill, obs_text=msgs[-1]["content"])


_SOLVER_CACHE: Dict[Tuple[int, str], Any] = {}
_NESTFUL_CK = NestfulChecker()


def _sokoban_solver(seed: int, difficulty: str):
    key = (int(seed), difficulty)
    if key not in _SOLVER_CACHE:
        task = SokobanTask()
        task.reset(seed, difficulty)
        _SOLVER_CACHE[key] = task.solver
        task.close()
    return _SOLVER_CACHE[key]


def checker_state(state: Dict[str, Any]):
    if state["env"] == "sokoban":
        from alc.checker.sokoban import SokobanCheckState
        snap = state.get("checker") or {}
        solver = _sokoban_solver(state["seed"], state["difficulty"])
        if snap.get("player") is not None and snap.get("boxes") is not None:
            st = SokobanState(
                player=tuple(snap["player"]),
                boxes=frozenset(tuple(b) for b in snap["boxes"]),
            )
            return SokobanCheckState(solver, st, snap.get("remaining_turns")), SokobanChecker()
        # Fallback: replay actions
        task = SokobanTask()
        task.reset(state["seed"], state["difficulty"])
        for a in state["actions_before"]:
            task.apply_action_name(a)
        out = SokobanCheckState(task.solver, task.state, task.max_turns - task.turn)
        task.close()
        return out, SokobanChecker()
    from alc.splits import _all_nestful
    smp = _all_nestful()[state["instance_id"]]
    st = _NESTFUL_CK.initial_state(smp)
    for h in state["history"]:
        _NESTFUL_CK.apply(st, h["action"])
    return st, _NESTFUL_CK


def parse_action(env: str, text: str) -> Any:
    if env == "sokoban":
        full = ANSWER_PREFILL + text
        if "</answer>" not in full.lower():
            full = full.rstrip() + "</answer>"
        from alc.sokoban.rollout import parse_ragen_actions
        _, names = parse_ragen_actions(full, enable_think=False, max_actions_per_turn=1)
        return names[0] if names else None
    kind, parsed = parse_interactive_object(text)
    return parsed if parsed is not None else {"raw": text}


def canonical_condition(policy: str, depth: Optional[int], exit_threshold: float, supports_depth: bool) -> str:
    p = Path(str(policy)).name if ("/" in str(policy) or str(policy).startswith(".")) else str(policy)
    if exit_threshold < 1.0 and supports_depth:
        return f"ouro_gate_{exit_threshold:g}"
    if p in ("qwen_sft",) or p.endswith("qwen_sft"):
        return "qwen"
    if p == "qwen_base":
        return "qwen_base"
    if p == "ouro_base":
        return f"ouro_base_d{depth or 4}"
    return f"ouro_d{depth or 4}" if supports_depth else p


def score_states(
    eng, states: List[Dict[str, Any]], *, condition: str, depth: Optional[int],
    exit_threshold: float, out_dir: Path, results_dir: Path, limit: Optional[int] = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    turns_path = out_dir / "rq1_turns.jsonl"
    if limit:
        states = states[:limit]
    # Assert prompt hashes identical across rebuild (byte-identical prompts)
    prompt_hashes: Dict[str, str] = {}
    rows = []
    t0 = time.time()
    gpu = getattr(eng, "gpu", None)
    for i, st in enumerate(states):
        ctx = rebuild_context(st)
        ph = prompt_hash(ctx.messages or [], ctx.prefill)
        key = st["state_hash"]
        if key in prompt_hashes and prompt_hashes[key] != ph:
            raise AssertionError(f"prompt hash drifted for state {key}")
        prompt_hashes[key] = ph
        gen = GenerationConfig(max_new_tokens=16 if st["env"] == "sokoban" else 128,
                               do_sample=False, temperature=0.0,
                               stop_strings=["</answer>"] if st["env"] == "sokoban" else None,
                               stop_on_complete_json_object=(st["env"] != "sokoban"),
                               stop_on_turn_end=(st["env"] != "sokoban"))
        res = eng.generate(ctx, gen, depth=depth if getattr(eng, "supports_depth", False) else None)
        action = parse_action(st["env"], res.text)
        ck_state, ck = checker_state(st)
        correct = False
        valid = action is not None and not (isinstance(action, dict) and "raw" in action)
        if st["env"] == "sokoban":
            valid = action is not None
            correct = bool(valid and ck.is_correct(ck_state, action, mode="strict"))
        else:
            correct = bool(valid and ck.is_correct(ck_state, action, mode="strict"))
        rl = getattr(res, "realized_loops", None) or []
        row = {
            "condition": condition,
            "env": st["env"],
            "difficulty": st["difficulty"],
            "instance_id": st["instance_id"],
            "turn_idx": st["turn_idx"],
            "turn_type": st["turn_type"],
            "position": st["position"],
            "kind": st["kind"],
            "state_hash": st["state_hash"],
            "prompt_hash": ph,
            "action": action if not isinstance(action, (dict, list)) else json.dumps(action, default=str),
            "raw_text": res.text,
            "correct": correct,
            "valid_format": valid,
            "depth": res.depth,
            "depth_per_turn": statistics.mean(rl) if rl else res.depth,
            "gen_tokens": res.generated_tokens,
            "prefill_tokens": res.prompt_tokens,
            "C_compute": (res.compute or {}).get("c_compute_turn"),
            "FLOPs": (res.compute or {}).get("flops_estimate"),
            "latency_s": res.latency_s,
            "gpu": gpu,
            "exit_threshold": exit_threshold,
            "record_type": "rq1_turn",
        }
        with open(turns_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
        rows.append(row)
        if (i + 1) % 100 == 0:
            acc = statistics.mean([1.0 if r["correct"] else 0.0 for r in rows])
            print(f"{condition}: {i + 1}/{len(states)} acc={acc:.3f}", flush=True)
    # Summary by turn type
    write_turn_type_summary(rows, condition, results_dir)
    print(f"{condition}: done {len(rows)} turns in {time.time() - t0:.1f}s", flush=True)


def write_turn_type_summary(rows: List[Dict[str, Any]], condition: str, results_dir: Path) -> None:
    from collections import defaultdict
    buckets: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for r in rows:
        buckets[(r["env"], r["turn_type"])].append(1.0 if r["correct"] else 0.0)
    path = results_dir / "turn_type_summary.csv"
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        fields = ["condition", "env", "turn_type", "n", "accuracy", "accuracy_ci95_lo", "accuracy_ci95_hi"]
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        for (env, tt), xs in sorted(buckets.items()):
            lo, hi = bootstrap_ci(xs)
            w.writerow({
                "condition": condition, "env": env, "turn_type": tt, "n": len(xs),
                "accuracy": statistics.mean(xs) if xs else None,
                "accuracy_ci95_lo": lo, "accuracy_ci95_hi": hi,
            })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-states", action="store_true")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--exit-threshold", type=float, default=1.0)
    ap.add_argument("--env", default="all")  # unused for scoring (states file has both)
    ap.add_argument("--difficulty", default="all")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=str(get_paths().outputs / "rq1_depth_sweep"))
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--states", default=None, help="Path to eval_b_states.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out)
    states_path = Path(args.states) if args.states else out_dir / "eval_b_states.jsonl"

    if args.build_states:
        build_all_states(states_path, split=args.split, limit=args.limit)
        return

    if not args.policy:
        ap.error("--policy is required unless --build-states")
    if not states_path.exists():
        print(f"states file missing; building → {states_path}", flush=True)
        build_all_states(states_path, split=args.split, limit=args.limit)

    eng = load_policy(args.policy, device=args.device, depth=args.depth, exit_threshold=args.exit_threshold)
    if getattr(eng, "supports_depth", False):
        eng.set_depth(args.depth, exit_threshold=args.exit_threshold)
    condition = canonical_condition(args.policy, args.depth, args.exit_threshold,
                                    getattr(eng, "supports_depth", False))
    states = load_states(states_path)
    if args.env in ("sokoban", "nestful"):
        states = [s for s in states if s["env"] == args.env]
    score_states(eng, states, condition=condition,
                 depth=args.depth if getattr(eng, "supports_depth", False) else None,
                 exit_threshold=args.exit_threshold, out_dir=out_dir,
                 results_dir=Path(args.results_dir), limit=args.limit)


if __name__ == "__main__":
    main()
