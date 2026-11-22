#!/usr/bin/env python3
"""RQ2.1 LaTeX tables → report/tables/<stem>.tex (bare booktabs tabulars; RQ2.1 §9).

* rq21_test_results — test success SFT vs GRPO (Eval A via RQ1 harness), 95% CIs
* rq21_compute_used — steps, episodes (rollout budget), tokens, FLOPs, GPU-hours
* rq21_hparams      — the shared GRPO hyperparameters actually used (configs/common/grpo_config.yaml)
* rq21_rewards      — the reward table (alc/rl/rewards.py defaults)
* rq21_stability    — per-run stability summary
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))
RES = STUDY / "results"
TAB = STUDY / "report" / "tables"


def write(stem: str, df: pd.DataFrame) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{stem}.tex").write_text(df.to_latex(index=False, escape=True, float_format=lambda x: f"{x:.3g}"))
    print("wrote", TAB / f"{stem}.tex")


def test_results() -> None:
    p = RES / "test_summary.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    d = d[(d["condition"] == "qwen") | d["condition"].str.startswith("rq21_")]
    d = d[d["difficulty"] != "all"] if "difficulty" in d else d
    d["model"] = d["condition"].map(lambda c: "Qwen SFT" if c == "qwen" else f"Qwen GRPO ({c})")
    d["success (95% CI)"] = d.apply(lambda r: f"{r.success_rate:.3f} [{r.success_ci95_lo:.3f}, {r.success_ci95_hi:.3f}]",
                                    axis=1)
    out = d[["model", "env", "difficulty", "n_episodes", "success (95% CI)", "valid_format_rate", "mean_turns",
             "mean_tokens_gen", "mean_flops", "mean_latency_s"]].sort_values(["env", "difficulty", "model"])
    write("rq21_test_results", out)


def compute_used() -> None:
    p = RES / "compute_used.csv"
    if p.exists():
        d = pd.read_csv(p)
        write("rq21_compute_used", d[["run_id", "gpu", "steps", "episodes", "tokens_gen", "tokens_prefill",
                                      "rollout_flops", "rollout_h", "update_h", "gpu_hours", "peak_mem_gb"]])


def stability() -> None:
    p = RES / "stability_summary.csv"
    if p.exists():
        write("rq21_stability", pd.read_csv(p).drop(columns=["seed"], errors="ignore"))


def hparams() -> None:
    cfg = yaml.safe_load((ROOT / "configs/common/grpo_config.yaml").read_text())
    rows = [{"setting": k, "value": str(v)} for k, v in cfg.items() if k != "wandb"]
    write("rq21_hparams", pd.DataFrame(rows))


def rewards() -> None:
    from alc.rl.rewards import NESTFUL_DEFAULTS, SOKOBAN_DEFAULTS

    rows = [{"env": "Sokoban", "component": k, "value": v} for k, v in SOKOBAN_DEFAULTS.items()]
    rows += [{"env": "NESTful", "component": k, "value": v} for k, v in NESTFUL_DEFAULTS.items()]
    write("rq21_rewards", pd.DataFrame(rows))


def main() -> None:
    test_results()
    compute_used()
    stability()
    hparams()
    rewards()


if __name__ == "__main__":
    main()
