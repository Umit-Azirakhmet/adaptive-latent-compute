#!/usr/bin/env python3
"""Val-split oracle labels for the RQ3 supervised baseline (handoff §5.2, DECISIONS R2, R4).

    # 1. CPU: build the val state set (RQ1's builder, our own output path)
    python .../build_val_labels.py states
    # 2a. GPU: Sokoban, batched greedy, d = 1..4 (resumable)
    python .../build_val_labels.py score-sokoban
    # 2b. GPU: NESTful, sequential, RQ1's unchanged run_eval_b.py (prints the 4 commands)
    python .../build_val_labels.py nestful-commands
    # 3. CPU: labels (v1 format) + fit/tune split
    python .../build_val_labels.py labels

Same rule and record format as labels v1 (``oracle_depth`` = smallest correct depth, else "none"); the
Sokoban rows come from a batched scorer (D9 near-tie caveat, R2). Nothing in RQ1's folders is written.
Output: ``results/oracle_labels_val.jsonl`` (+ ``_meta.json``) — val split, training/tuning data.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/rq1_depth_sweep/scripts"))

from alc.paths import get_paths  # noqa: E402

RESULTS = ROOT / "experiments/rq3_depth_controller/results"
DEPTHS = (1, 2, 3, 4)
PY = "/home/achowd10/miniconda3/envs/alc/bin/python"


def val_dir() -> Path:
    return get_paths().outputs / "rq3_depth_controller" / "val_labels"


def states_path() -> Path:
    return val_dir() / "eval_b_states_val.jsonl"


def sokoban_turns_path() -> Path:
    return val_dir() / "sokoban_batched" / "rq3_val_turns.jsonl"


def nestful_out() -> Path:
    return val_dir() / "nestful_seq"


def val_role(instance_id: str) -> str:
    """R4: deterministic split of val *instances*: tune ⅓, fit ⅔ (of which ¼ is the early-stopping fold)."""
    k = int(hashlib.sha256(str(instance_id).encode()).hexdigest()[:8], 16) % 6
    return "tune" if k < 2 else ("fit_es" if k == 2 else "fit")


def oracle_depth(correct: List[bool]) -> Any:
    return next((i + 1 for i, ok in enumerate(correct) if ok), "none")


def build_labels(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """v1-format labels from per-state rows (``condition`` ouro_d{d}); first row per (state, depth); only states
    scored at all four depths."""
    by: Dict[str, Dict[int, Dict[str, Any]]] = collections.defaultdict(dict)
    for t in rows:
        d = int(t["depth"])
        if t["condition"] != f"ouro_d{d}":
            raise ValueError(f"row {t['state_hash']}: condition {t['condition']} vs depth {d}")
        by[t["state_hash"]].setdefault(d, t)
    out = []
    for sh, m in by.items():
        if not all(d in m for d in DEPTHS):
            continue
        c = [bool(m[d]["correct"]) for d in DEPTHS]
        t = m[4]
        out.append({"env": t["env"], "instance_id": t["instance_id"], "turn_idx": t["turn_idx"],
                    "turn_type": t["turn_type"], "difficulty": t["difficulty"], "state_hash": sh,
                    "correct_at_depth": c, "oracle_depth": oracle_depth(c), "val_role": val_role(t["instance_id"])})
    return out


def test_state_hashes(path: Path) -> set:
    return {json.loads(l)["state_hash"] for l in path.read_text().splitlines() if l.strip()}


def repair_jsonl(p: Path) -> int:
    """Drop a truncated last line (crash mid-append) so resumed appends start on a clean line. Returns bytes cut."""
    if not p.exists() or p.stat().st_size == 0:
        return 0
    data = p.read_bytes()
    if data.endswith(b"\n"):
        return 0
    keep = data[: data.rfind(b"\n") + 1]
    p.write_bytes(keep)
    return len(data) - len(keep)


def read_jsonl(p: Path) -> List[Dict[str, Any]]:
    repair_jsonl(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


# ---------------------------------------------------------------------------------------------- steps
def cmd_states(a: argparse.Namespace) -> int:
    from run_eval_b import build_all_states

    p = states_path()
    if p.exists() and not a.force:
        print(f"{p} exists (use --force to rebuild)")
        return 0
    build_all_states(p, split="val", limit=a.limit)
    return 0


def sokoban_gen():
    from alc.interfaces.policy import GenerationConfig

    # exactly RQ1 Eval B's Sokoban decoding (run_eval_b.score_states)
    return GenerationConfig(max_new_tokens=16, do_sample=False, temperature=0.0, stop_strings=["</answer>"],
                            stop_on_complete_json_object=False, stop_on_turn_end=False)


def score_rows(eng: Any, states: List[Dict[str, Any]], depth: int, *, batch_size: int,
               max_batch_tokens: Optional[int]) -> List[Dict[str, Any]]:
    """Batched greedy Eval B scoring at one depth, rows in RQ1's ``rq1_turn`` format."""
    from run_eval_b import checker_state, parse_action, prompt_hash, rebuild_context

    from alc.rl.generation import sample_actions

    ctxs = [rebuild_context(s) for s in states]
    acts = sample_actions(eng, ctxs, sokoban_gen(), depth=depth, batch_size=batch_size, batched=True,
                          max_batch_tokens=max_batch_tokens)
    rows = []
    for s, c, o in zip(states, ctxs, acts):
        action = parse_action(s["env"], o.text)
        ck_state, ck = checker_state(s)
        valid = action is not None
        rows.append({"condition": f"ouro_d{depth}", "env": s["env"], "difficulty": s["difficulty"],
                     "instance_id": s["instance_id"], "turn_idx": s["turn_idx"], "turn_type": s["turn_type"],
                     "position": s["position"], "kind": s["kind"], "state_hash": s["state_hash"],
                     "prompt_hash": prompt_hash(c.messages or [], c.prefill), "action": action, "raw_text": o.text,
                     "correct": bool(valid and ck.is_correct(ck_state, action, mode="strict")), "valid_format": valid,
                     "depth": depth, "depth_per_turn": depth, "gen_tokens": o.generated_tokens,
                     "prefill_tokens": o.prompt_tokens, "C_compute": depth / 4, "FLOPs": o.flops,
                     "latency_s": o.latency_s, "gpu": getattr(eng, "gpu", None), "exit_threshold": 1.0,
                     "record_type": "rq3_val_turn", "batched": True})
    return rows


def cmd_score_sokoban(a: argparse.Namespace) -> int:
    from cache_features import unique_states

    sp = states_path()
    if not sp.exists():
        print(f"missing {sp}: run the 'states' step first")
        return 3
    states = unique_states(sp, "sokoban")[: a.limit]
    out = sokoban_turns_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    repair_jsonl(out)
    done = collections.defaultdict(set)
    for r in read_jsonl(out):
        done[int(r["depth"])].add(r["state_hash"])
    todo = {d: [s for s in states if s["state_hash"] not in done[d]] for d in DEPTHS}
    print({f"d{d}": len(v) for d, v in todo.items()}, f"of {len(states)} Sokoban val states")
    if a.dry_run or not any(todo.values()):
        return 0
    from alc.models import load_policy

    eng = load_policy(a.policy, device=a.device, depth=4)
    for d in DEPTHS:
        t0 = time.time()
        for k in range(0, len(todo[d]), a.chunk):
            rows = score_rows(eng, todo[d][k:k + a.chunk], d, batch_size=a.batch_size,
                              max_batch_tokens=a.max_batch_tokens)
            with open(out, "a") as f:
                for r in rows:
                    f.write(json.dumps(r, default=str) + "\n")
            n = k + len(rows)
            print(f"d{d}: {n}/{len(todo[d])}  acc {sum(r['correct'] for r in rows) / len(rows):.3f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
    return 0


def nestful_commands(policy: str = "ouro_sft") -> List[str]:
    s = ROOT / "experiments/rq1_depth_sweep/scripts/run_eval_b.py"
    o = nestful_out()
    return [f"{PY} {s} --policy {policy} --depth {d} --env nestful --split val --states {states_path()} "
            f"--out {o}/d{d} --results-dir {o}/d{d}/summaries" for d in DEPTHS]


def gpu_free_mib() -> Optional[int]:
    import subprocess

    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                      text=True)
        return min(int(x) for x in out.split())
    except Exception:
        return None


def wait_for_gpu(need_mib: int, max_wait_s: float, poll_s: float = 30.0, free_fn=gpu_free_mib, sleep=None) -> bool:
    """Wait until ``need_mib`` MiB are free (another lane may hold the GPU). True if reached, False on timeout."""
    import time as _t

    sleep = sleep or _t.sleep
    waited = 0.0
    while True:
        free = free_fn()
        if free is None or free >= need_mib:
            return True
        if waited >= max_wait_s:
            return False
        if waited == 0:
            print(f"waiting for {need_mib} MiB free GPU memory (now {free} MiB)", flush=True)
        sleep(poll_s)
        waited += poll_s


def cmd_nestful_depth(a: argparse.Namespace) -> int:
    """Resumable wrapper around RQ1's unchanged run_eval_b.py for one depth: only the not-yet-scored NESTful states
    are passed (RQ1's script appends and has no resume)."""
    import subprocess

    from cache_features import unique_states

    d = int(a.depth)
    out = nestful_out() / f"d{d}"
    out.mkdir(parents=True, exist_ok=True)
    turns = out / "rq1_turns.jsonl"
    cut = repair_jsonl(turns)
    if cut:
        print(f"dropped a truncated last line ({cut} bytes) from {turns}")
    done = {r["state_hash"] for r in read_jsonl(turns) if int(r["depth"]) == d}
    states = [s for s in unique_states(states_path(), "nestful") if s["state_hash"] not in done]
    print(f"nestful d{d}: {len(done)} scored, {len(states)} to do")
    if not states:
        (out / "DONE").write_text(f"{len(done)} states\n")
        return 0
    rem = out / "remaining_states.jsonl"
    rem.write_text("".join(json.dumps(s) + "\n" for s in states))
    cmd = [PY, str(ROOT / "experiments/rq1_depth_sweep/scripts/run_eval_b.py"), "--policy", a.policy, "--depth", str(d),
           "--env", "nestful", "--split", "val", "--states", str(rem), "--out", str(out),
           "--results-dir", str(out / "summaries")]
    if a.dry_run:
        print(" ".join(cmd))
        return 0
    # R13: sequential NESTful scoring peaks near 33 GB on long prompts; with an RL rollout on the same A100 it ran
    # out of memory. Wait for headroom and let the allocator return freed segments.
    if not wait_for_gpu(a.need_mib, a.max_wait_s):
        print(f"still < {a.need_mib} MiB free after {a.max_wait_s:.0f}s; starting anyway")
    import os

    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    rc = subprocess.call(cmd, env=env)
    if rc == 0:
        left = len(states) - len({r["state_hash"] for r in read_jsonl(turns) if int(r["depth"]) == d} - done)
        if left == 0:
            (out / "DONE").write_text(f"{len(done) + len(states)} states\n")
        else:
            print(f"run_eval_b exited 0 but {left} states are unscored")
            return 4
    return rc


def cmd_labels(a: argparse.Namespace) -> int:
    rows = [r for r in read_jsonl(sokoban_turns_path()) if r["env"] == "sokoban"]
    for p in sorted(nestful_out().glob("d[1-4]/rq1_turns.jsonl")):  # one dir per depth (parallel-safe)
        rows += [r for r in read_jsonl(p) if r["env"] == "nestful"]
    states = {}
    if states_path().exists():
        from cache_features import unique_states

        states = {s["state_hash"]: s for s in unique_states(states_path())}
    labels = build_labels(rows)
    stray = [l for l in labels if states and l["state_hash"] not in states]
    if stray:
        print(f"{len(stray)} labelled states are not in {states_path()}; stopping")
        return 3
    # Leakage guard (DECISIONS R11): RAGEN generates some identical easy boards under val and test seeds, so a
    # few val prompts are byte-identical to test states. They are excluded from the val labels.
    test_hashes = test_state_hashes(Path(a.test_labels))
    excluded = [l for l in labels if l["state_hash"] in test_hashes]
    labels = [l for l in labels if l["state_hash"] not in test_hashes]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for l in labels:
            f.write(json.dumps(l) + "\n")
    meta: Dict[str, Any] = {"created": dt.datetime.now().isoformat(timespec="seconds"), "split": "val",
                            "states_file": str(states_path()), "n_states_file": len(states),
                            "sokoban_source": "batched (build_val_labels.py score-sokoban)",
                            "nestful_source": "sequential (run_eval_b.py)",
                            "excluded_identical_to_test": len(excluded),
                            "excluded_by_env": dict(collections.Counter(l["env"] for l in excluded)), "per_env": {}}
    for env in ("sokoban", "nestful"):
        L = [l for l in labels if l["env"] == env]
        if not L:
            continue
        meta["per_env"][env] = {
            "states": len(L), "states_in_file": sum(1 for s in states.values() if s["env"] == env),
            "instances": len({l["instance_id"] for l in L}),
            "oracle_depth_hist": dict(collections.Counter(str(l["oracle_depth"]) for l in L)),
            "acc_at_depth": [sum(l["correct_at_depth"][d] for l in L) / len(L) for d in range(4)],
            "roles": dict(collections.Counter(l["val_role"] for l in L)),
            "role_instances": dict(collections.Counter(v for _, v in {(l["instance_id"], l["val_role"]) for l in L}))}
    out.with_name(out.stem + "_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["per_env"], indent=1))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("states")
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--force", action="store_true")
    k = sub.add_parser("score-sokoban")
    k.add_argument("--policy", default="ouro_sft")
    k.add_argument("--device", default=None)
    k.add_argument("--batch-size", type=int, default=64)
    k.add_argument("--max-batch-tokens", type=int, default=32768)
    k.add_argument("--chunk", type=int, default=512)
    k.add_argument("--limit", type=int, default=None)
    k.add_argument("--dry-run", action="store_true")
    sub.add_parser("nestful-commands")
    nd = sub.add_parser("nestful-depth")
    nd.add_argument("--depth", type=int, required=True, choices=[1, 2, 3, 4])
    nd.add_argument("--policy", default="ouro_sft")
    nd.add_argument("--dry-run", action="store_true")
    nd.add_argument("--need-mib", type=int, default=36000)
    nd.add_argument("--max-wait-s", type=float, default=7200)
    lb = sub.add_parser("labels")
    lb.add_argument("--out", default=str(RESULTS / "oracle_labels_val.jsonl"))
    lb.add_argument("--test-labels", default=str(ROOT / "experiments/rq1_depth_sweep/results/oracle_labels_v1.jsonl"))
    a = ap.parse_args(argv)
    if a.cmd == "states":
        return cmd_states(a)
    if a.cmd == "score-sokoban":
        return cmd_score_sokoban(a)
    if a.cmd == "nestful-depth":
        return cmd_nestful_depth(a)
    if a.cmd == "nestful-commands":
        print("\n".join(nestful_commands()))
        return 0
    return cmd_labels(a)


if __name__ == "__main__":
    sys.exit(main())
