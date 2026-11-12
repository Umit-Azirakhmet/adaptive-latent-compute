#!/usr/bin/env python3
"""Stage 1 SFT: stats / preview / dry run / full run for ouro_sft and qwen_sft.

    # data stats for both tokenizers + the shared drop list (examples > max_seq_len in EITHER)
    python experiments/common_setup/scripts/run_sft.py --stats
    # 3 rendered examples per env with the loss mask shown
    python experiments/common_setup/scripts/run_sft.py --model ouro --preview
    # 20-step dry run (no save)
    python experiments/common_setup/scripts/run_sft.py --model ouro --dry-run-steps 20
    # full run -> <adapters>/ouro_sft (LoRA + ALC_CARD.json)
    python experiments/common_setup/scripts/run_sft.py --model ouro
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from alc.engine_base import HFPolicyEngine, gpu_name  # noqa: E402
from alc.paths import get_paths, set_hf_offline  # noqa: E402
from alc.sft.data import read_jsonl  # noqa: E402
from alc.sft.train import (  # noqa: E402
    SFTConfig, attach_lora, build_engine, git_commit, render_with_mask, save_adapter, tokenize_examples, train,
)

HUB = {"ouro": "ByteDance/Ouro-1.4B", "qwen": "Qwen/Qwen3-1.7B-Base"}


class _TokOnly(HFPolicyEngine):
    """Tokenizer + prompt rendering only (no weights) for data statistics."""

    def __init__(self, path: str, trc: bool) -> None:  # noqa: D401
        from transformers import AutoTokenizer

        set_hf_offline()
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=trc)


def load_cfg(path: Path, model: str) -> SFTConfig:
    raw = yaml.safe_load(path.read_text())
    raw.pop("data_dir", None)
    return SFTConfig(model=model, **raw)


def data_dir(cfg_path: Path) -> Path:
    d = yaml.safe_load(cfg_path.read_text()).get("data_dir")
    return Path(d) if d else get_paths().outputs / "data" / "sft"


def load_ordered(ddir: Path):
    ex = {e.id: e for f in ("sokoban.jsonl", "nestful.jsonl") for e in read_jsonl(ddir / f)}
    order = json.loads((ddir / "order.json").read_text())
    drop = set(json.loads((ddir / "dropped_ids.json").read_text())) if (ddir / "dropped_ids.json").exists() else set()
    return [ex[i] for i in order if i not in drop], drop


def cmd_stats(cfg_path: Path) -> None:
    cfg = load_cfg(cfg_path, "ouro")
    ddir = data_dir(cfg_path)
    ex = {e.id: e for f in ("sokoban.jsonl", "nestful.jsonl") for e in read_jsonl(ddir / f)}
    p = get_paths()
    stats, too_long = {}, set()
    for fam, trc in (("ouro", True), ("qwen", False)):
        tok = _TokOnly(str(p.base_models[fam]), trc)
        rows = tokenize_examples(tok, list(ex.values()))
        im_end = tok.tokenizer.convert_tokens_to_ids("<|im_end|>")
        assert all(tok.encode_action(e.action)[-1] == im_end for e in list(ex.values())[:200])
        too_long |= {r.id for r in rows if len(r.input_ids) > cfg.max_seq_len}
        s = {}
        for env in ("sokoban", "nestful"):
            rr = [r for r in rows if r.env == env]
            L = [len(r.input_ids) for r in rr]
            A = [r.n_action for r in rr]
            s[env] = {"examples": len(rr), "seq_len_mean": statistics.mean(L), "seq_len_p95": sorted(L)[int(.95 * len(L))],
                      "seq_len_max": max(L), "action_len_mean": statistics.mean(A), "action_len_max": max(A),
                      "total_tokens": sum(L), "action_tokens": sum(A),
                      # inference caps (01 §4.2): Sokoban 16 new tokens, NESTful 128
                      "actions_over_cap": sum(a - 1 > (16 if env == "sokoban" else 128) for a in A)}
        stats[fam] = s
    (ddir / "dropped_ids.json").write_text(json.dumps(sorted(too_long)))
    stats["dropped_over_max_seq_len_either_tokenizer"] = len(too_long)
    stats["dropped_by_env"] = {e: sum(ex[i].env == e for i in too_long) for e in ("sokoban", "nestful")}
    stats["max_seq_len"] = cfg.max_seq_len
    (ddir / "token_stats.json").write_text(json.dumps(stats, indent=2))
    (ROOT / "experiments/common_setup/results/sft_token_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def cmd_preview(cfg_path: Path, model: str) -> None:
    from alc.sft.train import Tokenized  # noqa: F401

    p = get_paths()
    tok = _TokOnly(str(p.base_models[model]), model == "ouro")
    exs, _ = load_ordered(data_dir(cfg_path))
    for env in ("sokoban", "nestful"):
        picks = [e for e in exs if e.env == env]
        chosen = [next(e for e in picks if e.turn_idx == 0), next(e for e in picks if e.turn_idx > 0 and e.turn_type != "recovery"),
                  next(e for e in picks if e.turn_type == "recovery")]
        for e in chosen:
            print("=" * 100)
            print(f"[{env}] id={e.id} turn={e.turn_idx} type={e.turn_type} difficulty={e.difficulty}")
            print(render_with_mask(tok, e))


def card_for(cfg: SFTConfig, engine, summary, ddir: Path, dropped: int, n_examples: int) -> dict:
    p = get_paths()
    manifest = json.loads((ddir / "manifest.json").read_text())
    return {
        "name": f"{cfg.model}_sft",
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "base_model": {"hub_id": HUB[cfg.model], "revision": p.base_revision(cfg.model),
                       "local_path": str(p.base_models[cfg.model])},
        "trust_remote_code": cfg.model == "ouro",
        "adapter": {"type": "lora", "r": cfg.lora_r, "alpha": cfg.lora_alpha, "dropout": cfg.lora_dropout,
                    "target_modules": cfg.lora_targets, "merged": False},
        "ouro_training_depth": cfg.depth if cfg.model == "ouro" else None,
        "ouro_exit_gate": "off (early_exit_threshold=1.0)" if cfg.model == "ouro" else None,
        "training_data": {"files": manifest["files"], "dropped_over_max_seq_len": dropped,
                          "examples_used": n_examples, "builder_commit": manifest.get("git_commit"),
                          "sokoban": {k: manifest["sokoban"][k] for k in ("examples", "trajectories", "recovery_trajectories")},
                          "nestful": {k: manifest["nestful"][k] for k in ("examples", "sequences", "recovery_sequences")}},
        "hyperparameters": {k: v for k, v in vars(cfg).items()},
        "loss": "token-mean CE on action tokens only (prompt + prefill masked); Ouro logits from final loop",
        "git_commit": git_commit(ROOT),
        "gpu": gpu_name(engine.device),
        "train_time_s": summary["train_time_s"],
        "steps": summary["steps"],
        "final_train_loss": summary["final_loss"],
        "final_train_loss_mean_last50": summary["final_loss_mean_last50"],
        "tokens_seen": summary["tokens_seen"],
        "val_metrics_g1": None,
        "load": f"from alc.models import load_policy; load_policy('{cfg.model}_sft')",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/common/sft.yaml"))
    ap.add_argument("--model", choices=["ouro", "qwen"], default="ouro")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--dry-run-steps", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="adapter dir (default <adapters>/<model>_sft)")
    args = ap.parse_args()
    cfg_path = Path(args.config)
    if args.stats:
        return cmd_stats(cfg_path)
    if args.preview:
        return cmd_preview(cfg_path, args.model)

    cfg = load_cfg(cfg_path, args.model)
    ddir = data_dir(cfg_path)
    exs, drop = load_ordered(ddir)
    if args.dry_run_steps:
        cfg.max_steps = args.dry_run_steps
    engine = build_engine(cfg, device=args.device)
    lcfg = attach_lora(engine, cfg)
    engine.model.print_trainable_parameters()
    data = tokenize_examples(engine, exs)
    run = f"{cfg.model}_sft" + ("_dryrun" if args.dry_run_steps else "")
    logdir = get_paths().outputs / "sft" / run
    logdir.mkdir(parents=True, exist_ok=True)
    summary = train(engine, data, cfg, log_path=logdir / "train_log.jsonl")
    summary.update(examples=len(data), dropped=len(drop), gpu=gpu_name(engine.device))
    (logdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if args.dry_run_steps:
        return
    out = Path(args.out) if args.out else get_paths().adapters / f"{cfg.model}_sft"
    card = card_for(cfg, engine, summary, ddir, len(drop), len(data))
    card["peft_config"] = lcfg.to_dict() if hasattr(lcfg, "to_dict") else str(lcfg)
    save_adapter(engine, out, card)
    res = ROOT / "experiments/common_setup/results"
    (res / f"sft_{cfg.model}_train_log.jsonl").write_text((logdir / "train_log.jsonl").read_text())
    print("saved", out)


if __name__ == "__main__":
    main()
