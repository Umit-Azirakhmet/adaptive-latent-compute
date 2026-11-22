#!/usr/bin/env python3
"""RQ2.1 figures from results/*.csv → report/figures/<stem>.{pdf,png} (RQ2.1 §9).

    python experiments/rq2_1_qwen_grpo/scripts/collect_results.py   # first
    python experiments/rq2_1_qwen_grpo/analysis/make_figures.py

Colours (master plan A.4): Qwen SFT grey dashed, GRPO orange.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RES = STUDY / "results"
FIG = STUDY / "report" / "figures"
QWEN, GRPO = "#52514E", "#EB6834"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, stem: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / f"{stem}.pdf")


def learning_curves(df: pd.DataFrame) -> None:
    val = df.dropna(subset=["val/success_rate"]) if "val/success_rate" in df else df.iloc[0:0]
    if val.empty:
        return
    envs = sorted(val["env"].dropna().unique())
    fig, axes = plt.subplots(len(envs), 2, figsize=(7, 2.4 * len(envs)), squeeze=False)
    for r, env in enumerate(envs):
        for c, x in enumerate(("step", "episodes_seen")):
            ax = axes[r][c]
            for rid, g in val[val["env"] == env].groupby("run_id"):
                g = g.sort_values("step")
                ax.plot(g[x], g["val/success_rate"], color=GRPO, marker="o", ms=2, lw=1, label=f"GRPO ({rid[-2:]})")
                ax.axhline(g["val/success_rate"].iloc[0], color=QWEN, ls="--", lw=1, label="Qwen SFT (step 0)")
            ax.set_xlabel("Training step" if x == "step" else "Episodes seen")
            ax.set_ylabel("Val success rate")
            ax.set_title(env)
            h, lab = ax.get_legend_handles_labels()
            ax.legend(dict(zip(lab, h)).values(), dict(zip(lab, h)).keys(), frameon=False)
    save(fig, "rq21_learning_curves")


def stability(df: pd.DataFrame) -> None:
    tr = df.dropna(subset=["train/reward_mean"]) if "train/reward_mean" in df else df.iloc[0:0]
    if tr.empty:
        return
    panels = [("train/reward_mean", "Reward mean"), ("train/reward_var", "Reward variance"),
              ("update/entropy", "Policy entropy (nats/token)"), ("update/grad_norm", "Gradient norm"),
              ("update/kl", "KL to reference (per token)")]
    envs = sorted(tr["env"].dropna().unique())
    fig, axes = plt.subplots(len(envs), len(panels), figsize=(7, 1.9 * len(envs)), squeeze=False)
    for r, env in enumerate(envs):
        for c, (k, lab) in enumerate(panels):
            ax = axes[r][c]
            for _, g in tr[tr["env"] == env].groupby("run_id"):
                if k in g:
                    ax.plot(g["step"], g[k], color=GRPO, lw=0.8)
            ax.set_xlabel("Step")
            ax.set_ylabel(lab)
            if c == 0:
                ax.set_title(env, loc="left")
    save(fig, "rq21_stability")


def zero_var(df: pd.DataFrame) -> None:
    tr = df.dropna(subset=["grpo/zero_var_frac"]) if "grpo/zero_var_frac" in df else df.iloc[0:0]
    if tr.empty:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for (rid, env), g in tr.groupby(["run_id", "env"]):
        ax.plot(g["step"], 100 * g["grpo/zero_var_frac"], lw=1, label=env,
                color=GRPO, ls="-" if env == "sokoban" else ":")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Zero-variance groups (%)")
    ax.legend(frameon=False)
    save(fig, "rq21_zero_var_groups")


def turn_type_after_rl() -> None:
    p = RES / "eval" / "turn_type_summary.csv"
    if not p.exists():
        return
    tt = pd.read_csv(p)
    sft = tt[tt["condition"] == "qwen"]
    rl = tt[tt["condition"].str.startswith("rq21_")]
    if rl.empty:
        return
    envs = sorted(rl["env"].unique())
    order = ["planning", "dependency", "routine", "recovery"]
    fig, axes = plt.subplots(1, len(envs), figsize=(3.5 * len(envs), 2.4), squeeze=False)
    for ax, env in zip(axes[0], envs):
        for off, (name, d, col) in enumerate((("Qwen SFT", sft, QWEN), ("Qwen GRPO", rl, GRPO))):
            d = d[d["env"] == env].set_index("turn_type").reindex(order)
            xs = [i + (off - 0.5) * 0.38 for i in range(len(order))]
            err = [(d["accuracy"] - d["accuracy_ci95_lo"]).fillna(0), (d["accuracy_ci95_hi"] - d["accuracy"]).fillna(0)]
            ax.bar(xs, d["accuracy"], width=0.38, color=col, label=name, yerr=err, capsize=1.5, lw=0)
        ax.set_xticks(range(len(order)), order)
        ax.set_ylabel("Per-turn accuracy")
        ax.set_title(env)
        ax.legend(frameon=False)
    save(fig, "rq21_turn_type_after_rl")


def main() -> None:
    p = RES / "train_curves.csv"
    if p.exists():
        df = pd.read_csv(p)
        learning_curves(df)
        stability(df)
        zero_var(df)
    else:
        print("no results/train_curves.csv yet (run scripts/collect_results.py)")
    turn_type_after_rl()


if __name__ == "__main__":
    main()
