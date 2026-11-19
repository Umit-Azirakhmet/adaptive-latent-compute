#!/usr/bin/env python3
"""RQ1 Evaluation A — full episodes (designs_to_do/RQ1_depth_sweep.md §3).

Thin generalisation of ``experiments/common_setup/scripts/eval_g1.py``.

    export ALC_PATHS=configs/common/paths_3090.yaml HF_HUB_OFFLINE=1
    python experiments/rq1_depth_sweep/scripts/run_eval_a.py \\
        --policy ouro_sft --depth 4 --exit-threshold 1.0 \\
        --env sokoban --difficulty easy --split test --out outputs/rq1_depth_sweep

Also:
    --constrained          secondary view (condition name + _constrained)
    --official-nestful     single-shot nestful_official (separate metric family)
    --limit N              first N instances (debug)
"""

from __future__ import annotations

import argparse
import csv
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

from alc.constrained.schemas import interactive_turn_schema, sokoban_action_schema  # noqa: E402
from alc.interfaces.policy import GenerationConfig, merge_gen_config  # noqa: E402
from alc.jsonlog.jsonl_logger import JSONLLogger  # noqa: E402
from alc.models import load_policy  # noqa: E402
from alc.nestful.env import NestfulInteractiveTask  # noqa: E402
from alc.nestful.official_eval import (  # noqa: E402
    load_nestful_samples,
    run_official_inference,
    score_with_official_scorer,
)
from alc.paths import get_paths  # noqa: E402
from alc.rollout import run_episode  # noqa: E402
from alc.sokoban.env import SokobanTask  # noqa: E402
from alc.splits import nestful_ids, nestful_samples, sokoban_seeds  # noqa: E402

# Reuse G1 bootstrap (n=2000, seed=0).
sys.path.insert(0, str(ROOT / "experiments/common_setup/scripts"))
from eval_g1 import bootstrap_ci, summarize as _g1_summarize  # noqa: E402

STUDY = "rq1_depth_sweep"
SOKOBAN_N_PER_DIFF = 300
GATE_TAUS = (0.3, 0.5, 0.7, 0.9)
RESULTS = ROOT / "experiments/rq1_depth_sweep/results"
SUMMARY_FIELDS = [
    "condition", "env", "difficulty", "split", "n_episodes", "success_rate",
    "success_ci95_lo", "success_ci95_hi", "valid_format_rate", "mean_turns",
    "mean_tokens_gen", "mean_tokens_prefill", "mean_flops", "mean_C_compute",
    "mean_latency_s", "depth", "exit_threshold", "constrained", "gpu", "metric_family",
]


def expected_n(env: str, difficulty: str, split: str = "test") -> int:
    if env == "sokoban":
        return min(SOKOBAN_N_PER_DIFF, len(sokoban_seeds(split, difficulty)))
    if env == "nestful":
        return len(nestful_ids(split, difficulty))
    if env == "nestful_official":
        return len(nestful_ids(split))
    raise ValueError(env)


def cell_json_path(results_dir: Path, condition: str, env: str, difficulty: str) -> Path:
    if env == "nestful_official":
        return results_dir / f"eval_a_{condition}_nestful_official.json"
    return results_dir / f"eval_a_{condition}_{env}_{difficulty}.json"


def cell_complete(results_dir: Path, condition: str, env: str, difficulty: str,
                  split: str = "test") -> bool:
    p = cell_json_path(results_dir, condition, env, difficulty)
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text())
    except Exception:
        return False
    n = d.get("n_episodes")
    return n is not None and int(n) == expected_n(env, difficulty, split)


def summary_row_from_eval_json(path: Path) -> Dict[str, Any]:
    d = json.loads(path.read_text())
    ci = d.get("success_ci95") or [None, None]
    if isinstance(ci, list) and len(ci) == 2:
        lo, hi = ci
    else:
        lo = hi = None
    constrained = bool(d.get("constrained", False))
    cond = d.get("condition") or ""
    if constrained and not str(cond).endswith("_constrained"):
        cond = f"{cond}_constrained"
    return {
        "condition": cond,
        "env": d.get("env"),
        "difficulty": d.get("difficulty"),
        "split": d.get("split", "test"),
        "n_episodes": d.get("n_episodes"),
        "success_rate": d.get("success_rate"),
        "success_ci95_lo": lo,
        "success_ci95_hi": hi,
        "valid_format_rate": d.get("valid_format_rate") or d.get("mean_valid_format_rate"),
        "mean_turns": d.get("mean_turns"),
        "mean_tokens_gen": d.get("mean_tokens_gen"),
        "mean_tokens_prefill": d.get("mean_tokens_prefill"),
        "mean_flops": d.get("mean_flops"),
        "mean_C_compute": d.get("mean_C_compute"),
        "mean_latency_s": d.get("mean_latency_s"),
        "depth": d.get("depth"),
        "exit_threshold": d.get("exit_threshold", 1.0),
        "constrained": constrained,
        "gpu": d.get("gpu"),
        "metric_family": d.get("metric_family"),
    }


def rebuild_episode_summary(results_dir: Path) -> Path:
    """Rewrite episode_summary.csv from complete eval_a_*.json (no duplicates)."""
    rows = []
    for p in sorted(results_dir.glob("eval_a_*.json")):
        try:
            rows.append(summary_row_from_eval_json(p))
        except Exception as e:
            print(f"skip {p.name}: {e}", flush=True)
    out = results_dir / "episode_summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in SUMMARY_FIELDS})
    # Gate summary from gate conditions
    gate_rows = [r for r in rows if str(r.get("condition", "")).startswith("ouro_gate_")]
    gp = results_dir / "gate_summary.csv"
    if gate_rows:
        gfields = ["condition", "env", "difficulty", "exit_threshold", "success_rate",
                   "success_ci95_lo", "success_ci95_hi", "mean_C_compute", "mean_flops",
                   "n_episodes", "gpu"]
        with open(gp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=gfields, extrasaction="ignore")
            w.writeheader()
            for r in gate_rows:
                w.writerow({k: r.get(k) for k in gfields})
    print(f"rebuilt {out} ({len(rows)} rows)", flush=True)
    return out


def missing_eval_a_jobs(results_dir: Path, split: str = "test") -> List[Dict[str, Any]]:
    """All Eval A jobs required by the RQ1 plan that are not yet complete."""
    jobs: List[Dict[str, Any]] = []
    env_cells = [("sokoban", d) for d in ("easy", "medium", "hard")] + \
                [("nestful", d) for d in ("2", "3", "4+")]

    def add(policy, depth, exit_threshold, constrained, env, diff, official=False):
        # condition name without loading engine
        if exit_threshold < 1.0:
            cond = f"ouro_gate_{exit_threshold:g}"
        elif policy == "qwen_sft":
            cond = "qwen"
        else:
            cond = f"ouro_d{depth}"
        if constrained:
            cond = f"{cond}_constrained"
        env_key = "nestful_official" if official else env
        diff_key = "all" if official else diff
        if cell_complete(results_dir, cond, env_key, diff_key, split):
            return
        jobs.append({
            "policy": policy, "depth": depth, "exit_threshold": exit_threshold,
            "constrained": constrained, "env": env if not official else "official",
            "difficulty": diff, "official": official, "condition": cond,
        })

    for d in (1, 2, 3, 4):
        for env, diff in env_cells:
            add("ouro_sft", d, 1.0, False, env, diff)
    for env, diff in env_cells:
        add("qwen_sft", 4, 1.0, False, env, diff)
    for tau in GATE_TAUS:
        for env, diff in env_cells:
            add("ouro_sft", 4, tau, False, env, diff)
    for d in (1, 2, 3, 4):
        for env, diff in env_cells:
            add("ouro_sft", d, 1.0, True, env, diff)
    for d in (1, 2, 3, 4):
        add("ouro_sft", d, 1.0, False, "nestful", "2", official=True)
    add("qwen_sft", 4, 1.0, False, "nestful", "2", official=True)
    return jobs


def canonical_condition(policy: str, depth: Optional[int], exit_threshold: float, constrained: bool,
                        supports_depth: bool) -> str:
    """Plan §2 condition names."""
    p = Path(str(policy)).name if "/" in str(policy) or str(policy).startswith(".") else str(policy)
    if exit_threshold < 1.0 and supports_depth:
        name = f"ouro_gate_{exit_threshold:g}"
    elif p in ("qwen_sft",) or (p.endswith("qwen_sft")):
        name = "qwen"
    elif p in ("qwen_base",):
        name = "qwen_base"
    elif p in ("ouro_base",):
        name = f"ouro_base_d{depth or 4}"
    else:  # ouro_sft or adapter path treated as ouro
        name = f"ouro_d{depth or 4}" if supports_depth else p
    return f"{name}_constrained" if constrained else name


def eval_set_rows(split: str = "test") -> List[Dict[str, Any]]:
    rows = []
    for diff in ("easy", "medium", "hard"):
        seeds = sokoban_seeds(split, diff)[:SOKOBAN_N_PER_DIFF]
        for i, s in enumerate(seeds):
            rows.append({"env": "sokoban", "difficulty": diff, "instance_id": f"sokoban-{diff}-{s}",
                         "seed_or_id": s, "index": i, "split": split})
    for bucket in ("2", "3", "4+"):
        for i, sid in enumerate(nestful_ids(split, bucket)):
            rows.append({"env": "nestful", "difficulty": bucket, "instance_id": sid,
                         "seed_or_id": sid, "index": i, "split": split})
    return rows


def write_eval_sets_csv(path: Path, split: str = "test") -> List[Dict[str, Any]]:
    rows = eval_set_rows(split)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def instance_list(env: str, difficulty: str, split: str, limit: Optional[int]) -> Tuple[Any, List[Any], str]:
    if env == "sokoban":
        task = SokobanTask()
        ids = sokoban_seeds(split, difficulty)[:SOKOBAN_N_PER_DIFF]
        if limit:
            ids = ids[:limit]
        return task, ids, difficulty
    if env in ("nestful", "nestful_interactive"):
        task = NestfulInteractiveTask()
        ids = nestful_ids(split, difficulty)
        if limit:
            ids = ids[:limit]
        return task, ids, difficulty
    raise ValueError(f"unknown env {env}")


def constrained_gen(env_name: str, base: GenerationConfig, sample=None) -> GenerationConfig:
    if env_name == "sokoban":
        return merge_gen_config(base, GenerationConfig(
            constrained_decoding=True, json_schema=sokoban_action_schema()))
    # NESTful interactive
    tools = sample.tools if sample is not None else [{"name": "unknown_tool"}]
    return merge_gen_config(base, GenerationConfig(
        constrained_decoding=True,
        json_schema=interactive_turn_schema(tools, allow_final=True),
    ))


def episode_row(ep, turns, *, condition, env, difficulty, instance_id, gpu, depth, exit_threshold) -> Dict[str, Any]:
    invalid = sum(1 for t in turns if t.valid_format is False)
    vfr = statistics.mean([1.0 if t.valid_format else 0.0 for t in turns]) if turns else None
    # realized mean loops/token for gate (else configured depth)
    depth_vals = []
    for t in turns:
        rl = (t.meta or {}).get("realized_loops") if isinstance(t.meta, dict) else None
        if rl:
            depth_vals.extend(rl)
        elif t.depth is not None:
            depth_vals.append(float(t.depth))
    return {
        "condition": condition,
        "env": env,
        "difficulty": difficulty,
        "instance_id": instance_id,
        "solved": bool(ep.solved),
        "turns_used": ep.turns,
        "invalid_turns": invalid,
        "valid_format_rate": vfr,
        "depth_per_turn": statistics.mean(depth_vals) if depth_vals else None,
        "gen_tokens": ep.tokens_gen,
        "prefill_tokens": ep.tokens_prefill,
        "C_compute": ep.C_compute,
        "FLOPs": ep.flops_estimate,
        "latency_s": ep.latency_s,
        "gpu": gpu,
        "depth": depth,
        "exit_threshold": exit_threshold,
        "record_type": "episode",
    }


def append_summary(path: Path, row: Dict[str, Any]) -> None:
    """Append one row; prefer :func:`rebuild_episode_summary` after a batch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k) for k in SUMMARY_FIELDS})


def run_interactive(
    eng, env_name: str, difficulty: str, split: str, *,
    condition: str, depth: Optional[int], exit_threshold: float,
    constrained: bool, limit: Optional[int], out_dir: Path, results_dir: Path,
    skip_existing: bool = True,
) -> Optional[Dict[str, Any]]:
    if skip_existing and limit is None and cell_complete(results_dir, condition, env_name, difficulty, split):
        print(f"skip existing {condition} {env_name}/{difficulty}", flush=True)
        return None
    task, ids, diff = instance_list(env_name, difficulty, split, limit)
    raw_path = out_dir / "rq1_episodes.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    eps, all_turns = [], []
    t0 = time.time()
    gpu = getattr(eng, "gpu", None)
    with JSONLLogger(str(raw_path)) as lg:
        for i, sid in enumerate(ids):
            # Per-turn constrained schema for NESTful needs the sample's tool catalog.
            gen_override = None
            if constrained:
                sample = None
                if env_name != "sokoban":
                    from alc.splits import _all_nestful
                    sample = _all_nestful()[sid if isinstance(sid, str) else sid]
                # Applied inside a custom loop when constrained + nestful: use run_episode
                # with a merged gen_config; for nestful allow_final toggles mid-episode so
                # we pass a permissive schema (tool ∪ final) — same as Task A interactive CD.
                gen_override = constrained_gen(
                    "sokoban" if env_name == "sokoban" else "nestful",
                    task.gen_config(),
                    sample=sample,
                )
            ep, tr = run_episode(
                eng, task, sid, diff, depth=depth if getattr(eng, "supports_depth", False) else None,
                gen_config=gen_override,
                logger=lg,
                run_meta={"run_id": f"rq1_{condition}_{env_name}_{diff}", "study": STUDY,
                          "split": split, "method": "sft" if "sft" in str(getattr(eng, "name", "")) else "base"},
            )
            # Enrich episode log with RQ1 fields
            row = episode_row(ep, tr, condition=condition, env=env_name, difficulty=diff,
                              instance_id=getattr(task, "instance_id", str(sid)),
                              gpu=gpu, depth=depth, exit_threshold=exit_threshold)
            # Compact RQ1 episode line (Turn/Episode records already logged by run_episode)
            from alc.jsonlog.jsonl_logger import dumps_record
            with open(raw_path, "a", encoding="utf-8") as f:
                f.write(dumps_record({**row, "record_type": "rq1_episode"}) + "\n")
            eps.append(ep)
            all_turns.extend(tr)
            if (i + 1) % 25 == 0:
                print(f"{condition} {env_name}/{diff}: {i + 1}/{len(ids)} "
                      f"success={sum(e.solved for e in eps) / len(eps):.3f}", flush=True)

    meta = {
        "condition": condition, "policy": getattr(eng, "name", None), "env": env_name,
        "difficulty": diff, "split": split, "depth": depth, "exit_threshold": exit_threshold,
        "constrained": constrained, "gpu": gpu,
        "metric_family": "ragen_sokoban" if env_name == "sokoban" else "nestful_interactive",
        "n_episodes": len(eps),
    }
    s = _g1_summarize(eps, all_turns, meta)
    s["wall_time_s"] = time.time() - t0
    s["mean_valid_format_rate"] = s.get("valid_format_rate")
    s["success_ci95"] = bootstrap_ci([1.0 if e.solved else 0.0 for e in eps])
    # episode_summary.csv one row per condition×env×difficulty
    append_summary(results_dir / "episode_summary.csv", {
        "condition": condition, "env": env_name, "difficulty": diff, "split": split,
        "n_episodes": s["n_episodes"], "success_rate": s["success_rate"],
        "success_ci95_lo": s["success_ci95"][0], "success_ci95_hi": s["success_ci95"][1],
        "valid_format_rate": s["valid_format_rate"], "mean_turns": s["mean_turns"],
        "mean_tokens_gen": s["mean_tokens_gen"], "mean_tokens_prefill": s["mean_tokens_prefill"],
        "mean_flops": s["mean_flops"], "mean_C_compute": s["mean_C_compute"],
        "mean_latency_s": s["mean_latency_s"], "depth": depth, "exit_threshold": exit_threshold,
        "constrained": constrained, "gpu": gpu, "metric_family": meta["metric_family"],
    })
    if exit_threshold < 1.0:
        append_summary(results_dir / "gate_summary.csv", {
            "condition": condition, "env": env_name, "difficulty": diff,
            "exit_threshold": exit_threshold, "success_rate": s["success_rate"],
            "success_ci95_lo": s["success_ci95"][0], "success_ci95_hi": s["success_ci95"][1],
            "mean_C_compute": s["mean_C_compute"], "mean_flops": s["mean_flops"],
            "mean_depth_per_turn": statistics.mean(
                [statistics.mean((t.meta or {}).get("realized_loops") or [t.depth or 0]) for t in all_turns]
            ) if all_turns else None,
            "n_episodes": s["n_episodes"], "gpu": gpu,
        })
    # Persist condition/constrained on the JSON so resume + summary rebuild work
    s["condition"] = condition
    s["env"] = env_name
    s["difficulty"] = diff
    s["exit_threshold"] = exit_threshold
    s["constrained"] = constrained
    (results_dir / f"eval_a_{condition}_{env_name}_{diff}.json").write_text(
        json.dumps(s, indent=2, default=str))
    print(json.dumps({k: s[k] for k in ("condition", "n_episodes", "success_rate", "success_ci95",
                                        "valid_format_rate", "mean_C_compute")}, default=str), flush=True)
    return s


def run_official(eng, *, condition: str, depth: Optional[int], split: str, limit: Optional[int],
                 out_dir: Path, results_dir: Path, skip_existing: bool = True) -> Optional[Dict[str, Any]]:
    if skip_existing and limit is None and cell_complete(results_dir, condition, "nestful_official", "all", split):
        print(f"skip existing {condition} nestful_official", flush=True)
        return None
    ids = set(nestful_ids(split))
    samples = [s for s in load_nestful_samples() if s.sample_id in ids]
    if limit:
        samples = samples[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "rq1_official_nestful.jsonl"
    t0 = time.time()
    with JSONLLogger(str(raw)) as lg:
        preds = run_official_inference(eng, samples, logger=lg)
    scores = score_with_official_scorer(preds)
    # Upstream returns nested dicts; pull common scalar metrics when present.
    def _flat_scores(obj, prefix=""):
        out = {}
        if isinstance(obj, dict):
            for k, v in obj.items():
                key = f"{prefix}{k}" if not prefix else f"{prefix}_{k}"
                if isinstance(v, (int, float, str, bool)) or v is None:
                    out[key] = v
                elif isinstance(v, dict):
                    out.update(_flat_scores(v, key))
        return out
    flat_scores = _flat_scores(scores) if isinstance(scores, dict) else {}
    success = flat_scores.get("win_rate") or flat_scores.get("exact_match") or flat_scores.get("success_rate")
    row = {
        "condition": condition, "env": "nestful_official", "difficulty": "all", "split": split,
        "n_episodes": len(samples), "success_rate": success,
        "metric_family": "nestful_official", "depth": depth, "gpu": getattr(eng, "gpu", None),
        "scores": scores, "wall_time_s": time.time() - t0,
    }
    append_summary(results_dir / "episode_summary.csv", {
        "condition": condition, "env": "nestful_official", "difficulty": "all", "split": split,
        "n_episodes": len(samples), "success_rate": success,
        "success_ci95_lo": None, "success_ci95_hi": None,
        "valid_format_rate": flat_scores.get("parse_rate"),
        "mean_turns": None, "mean_tokens_gen": None, "mean_tokens_prefill": None,
        "mean_flops": None, "mean_C_compute": None, "mean_latency_s": None,
        "depth": depth, "exit_threshold": 1.0, "constrained": False,
        "gpu": getattr(eng, "gpu", None), "metric_family": "nestful_official",
    })
    row["condition"] = condition
    row["constrained"] = False
    row["exit_threshold"] = 1.0
    row["metric_family"] = "nestful_official"
    row["difficulty"] = "all"
    (results_dir / f"eval_a_{condition}_nestful_official.json").write_text(
        json.dumps(row, indent=2, default=str))
    print(json.dumps({"condition": condition, "official": flat_scores}, default=str), flush=True)
    return row


def run_one_job(job: Dict[str, Any], *, out_dir: Path, results_dir: Path, split: str,
                device: Optional[str], limit: Optional[int], skip_existing: bool) -> None:
    eng = load_policy(job["policy"], device=device, depth=job["depth"],
                      exit_threshold=job["exit_threshold"])
    if getattr(eng, "supports_depth", False):
        eng.set_depth(job["depth"], exit_threshold=job["exit_threshold"])
    condition = canonical_condition(job["policy"], job["depth"], job["exit_threshold"],
                                    job["constrained"], getattr(eng, "supports_depth", False))
    if job.get("official"):
        run_official(eng, condition=condition,
                     depth=job["depth"] if getattr(eng, "supports_depth", False) else None,
                     split=split, limit=limit, out_dir=out_dir, results_dir=results_dir,
                     skip_existing=skip_existing)
        return
    if job["env"] == "all" or job.get("difficulty") == "all":
        cells = []
        if job["env"] in ("sokoban", "all"):
            cells += [("sokoban", d) for d in ("easy", "medium", "hard")]
        if job["env"] in ("nestful", "all"):
            cells += [("nestful", d) for d in ("2", "3", "4+")]
    else:
        cells = [(job["env"], job["difficulty"])]
    for env_name, diff in cells:
        run_interactive(
            eng, env_name, diff, split,
            condition=condition,
            depth=job["depth"] if getattr(eng, "supports_depth", False) else None,
            exit_threshold=job["exit_threshold"], constrained=job["constrained"],
            limit=limit, out_dir=out_dir, results_dir=results_dir,
            skip_existing=skip_existing,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--exit-threshold", type=float, default=1.0)
    ap.add_argument("--env", default="sokoban",
                    help="sokoban | nestful | all")
    ap.add_argument("--difficulty", default="all",
                    help="easy|medium|hard|2|3|4+|all")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=str(get_paths().outputs / "rq1_depth_sweep"))
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--constrained", action="store_true")
    ap.add_argument("--official-nestful", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--include-base", action="store_true",
                    help="Allow ouro_base / qwen_base (optional §2).")
    ap.add_argument("--skip-existing", action="store_true", default=True,
                    help="Skip cells with a complete eval_a_*.json (default on).")
    ap.add_argument("--force", action="store_true",
                    help="Re-run even if eval_a_*.json is complete.")
    ap.add_argument("--resume-missing", action="store_true",
                    help="Run every incomplete Eval A cell (fixed/gate/qwen/constrained/official).")
    ap.add_argument("--rebuild-summary", action="store_true",
                    help="Only rebuild episode_summary.csv from eval_a_*.json.")
    ap.add_argument("--list-missing", action="store_true",
                    help="Print incomplete Eval A jobs and exit.")
    args = ap.parse_args()

    out_dir = Path(args.out)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    skip_existing = args.skip_existing and not args.force

    if args.rebuild_summary:
        rebuild_episode_summary(results_dir)
        return

    if args.list_missing or args.resume_missing:
        jobs = missing_eval_a_jobs(results_dir, args.split)
        print(f"{len(jobs)} missing Eval A jobs", flush=True)
        for j in jobs:
            print(j, flush=True)
        if args.list_missing and not args.resume_missing:
            return
        write_eval_sets_csv(results_dir / "rq1_eval_sets.csv", args.split)
        # Group by (policy, depth, exit_threshold, constrained, official) to load model once
        from collections import OrderedDict
        groups: "OrderedDict[tuple, List[Dict[str, Any]]]" = OrderedDict()
        for j in jobs:
            key = (j["policy"], j["depth"], j["exit_threshold"], j["constrained"], j["official"])
            groups.setdefault(key, []).append(j)
        for key, group in groups.items():
            policy, depth, exit_threshold, constrained, official = key
            print(f"=== load {policy} depth={depth} exit={exit_threshold} "
                  f"constrained={constrained} official={official} ({len(group)} cells) ===", flush=True)
            eng = load_policy(policy, device=args.device, depth=depth, exit_threshold=exit_threshold)
            if getattr(eng, "supports_depth", False):
                eng.set_depth(depth, exit_threshold=exit_threshold)
            condition = canonical_condition(policy, depth, exit_threshold, constrained,
                                            getattr(eng, "supports_depth", False))
            if official:
                run_official(eng, condition=condition,
                             depth=depth if getattr(eng, "supports_depth", False) else None,
                             split=args.split, limit=args.limit, out_dir=out_dir,
                             results_dir=results_dir, skip_existing=skip_existing)
            else:
                for j in group:
                    run_interactive(
                        eng, j["env"], j["difficulty"], args.split,
                        condition=condition,
                        depth=depth if getattr(eng, "supports_depth", False) else None,
                        exit_threshold=exit_threshold, constrained=constrained,
                        limit=args.limit, out_dir=out_dir, results_dir=results_dir,
                        skip_existing=skip_existing,
                    )
            rebuild_episode_summary(results_dir)
        rebuild_episode_summary(results_dir)
        still = missing_eval_a_jobs(results_dir, args.split)
        print(f"resume done; still missing {len(still)}", flush=True)
        for j in still:
            print("STILL", j, flush=True)
        return

    if not args.policy:
        ap.error("--policy is required unless --resume-missing / --list-missing / --rebuild-summary")

    write_eval_sets_csv(results_dir / "rq1_eval_sets.csv", args.split)

    eng = load_policy(args.policy, device=args.device, depth=args.depth,
                      exit_threshold=args.exit_threshold, dtype=None)
    if getattr(eng, "supports_depth", False):
        eng.set_depth(args.depth, exit_threshold=args.exit_threshold)

    condition = canonical_condition(args.policy, args.depth, args.exit_threshold,
                                    args.constrained, getattr(eng, "supports_depth", False))

    if args.official_nestful:
        run_official(eng, condition=condition, depth=args.depth if getattr(eng, "supports_depth", False) else None,
                     split=args.split, limit=args.limit, out_dir=out_dir, results_dir=results_dir,
                     skip_existing=skip_existing)
        rebuild_episode_summary(results_dir)
        return

    envs = []
    if args.env in ("sokoban", "all"):
        diffs = ("easy", "medium", "hard") if args.difficulty == "all" else (args.difficulty,)
        for d in diffs:
            envs.append(("sokoban", d))
    if args.env in ("nestful", "nestful_interactive", "all"):
        diffs = ("2", "3", "4+") if args.difficulty == "all" else (args.difficulty,)
        for d in diffs:
            envs.append(("nestful", d))

    for env_name, diff in envs:
        run_interactive(
            eng, env_name, diff, args.split,
            condition=condition, depth=args.depth if getattr(eng, "supports_depth", False) else None,
            exit_threshold=args.exit_threshold, constrained=args.constrained,
            limit=args.limit, out_dir=out_dir, results_dir=results_dir,
            skip_existing=skip_existing,
        )
    rebuild_episode_summary(results_dir)


if __name__ == "__main__":
    main()
