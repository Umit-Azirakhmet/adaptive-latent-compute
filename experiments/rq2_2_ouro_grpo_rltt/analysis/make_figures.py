#!/usr/bin/env python3
"""RQ2.2 figures from results/*.csv → report/figures/<stem>.{pdf,png} (RQ2.2 §10). Run collect_results.py first.

Stems: rq22_learning_curves, rq22_stability, rq22_per_loop_accuracy, rq22_depth_curves_before_after,
rq22_loop_agreement. A figure without data is skipped (reported), never faked.
Colours: master plan A.4 (Ouro SFT = Ouro d=4 blue, GRPO orange, RLTT aqua, Qwen grey dashed, d=k blue ramp).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_table import group, pooled_by_depth, read_csv  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RES = STUDY / "results"
FIG = STUDY / "report" / "figures"
QWEN_CURVES = STUDY.parent / "rq2_1_qwen_grpo" / "results" / "train_curves.csv"
RQ1_EVAL = STUDY.parent / "rq1_depth_sweep" / "results" / "episode_summary.csv"
QWEN, GRPO, RLTT, SFT, GATE = "#52514E", "#EB6834", "#1BAF7A", "#104281", "#EDA100"
DEPTH = {1: "#86B6EF", 2: "#3987E5", 3: "#256ABF", 4: "#104281"}
METHODS = {"grpo": ("Ouro GRPO", GRPO, "-"), "rltt": ("Ouro RLTT", RLTT, "-"),
           "rltt_linear": ("Ouro RLTT (w ∝ k)", RLTT, ":"), "rltt_exit_pdf": ("Ouro RLTT (exit PDF)", RLTT, "--")}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, stem: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / f"{stem}.pdf")


def skip(stem: str, why: str) -> None:
    print(f"skip {stem}: {why}")


def legend(ax) -> None:
    h, lab = ax.get_legend_handles_labels()
    if h:
        u = dict(zip(lab, h))
        ax.legend(u.values(), u.keys(), frameon=False)


def xy(rows, x, y):
    pts = sorted((r[x], r[y]) for r in rows if r.get(x) is not None and r.get(y) is not None)
    return [p[0] for p in pts], [p[1] for p in pts]


def learning_curves(rows, qwen) -> None:
    val = [r for r in rows if r.get("val/success_rate") is not None]
    if not val:
        return skip("rq22_learning_curves", "no val rows")
    envs = sorted({r["env"] for r in val})
    fig, axes = plt.subplots(1, len(envs), figsize=(3.5 * len(envs), 2.5), squeeze=False)
    for ax, env in zip(axes[0], envs):
        mine = [r for r in val if r["env"] == env]
        for (m, _), g in group(mine, "method", "run_id").items():
            name, col, ls = METHODS.get(m, (m, "black", "-"))
            ax.plot(*xy(g, "episodes_seen", "val/success_rate"), color=col, ls=ls, marker="o", ms=2, lw=1, label=name)
        s0 = [r["val/success_rate"] for r in mine if r["step"] == 0]
        if s0:
            ax.axhline(sum(s0) / len(s0), color=SFT, lw=0.8, ls="-.", label="Ouro SFT (step 0)")
        for _, g in group([r for r in qwen if r.get("env") == env], "run_id").items():
            x, y = xy(g, "episodes_seen", "val/success_rate")
            if x:
                ax.plot(x, y, color=QWEN, ls="--", lw=1, label="Qwen GRPO")
        ax.set_xlabel("Episodes seen")
        ax.set_ylabel("Val success rate")
        ax.set_title(env)
        legend(ax)
    save(fig, "rq22_learning_curves")


def stability(rows) -> None:
    panels = [("train/reward_mean", "Reward mean"), ("train/reward_var", "Reward variance"),
              ("update/entropy", "Entropy (nats/token)"), ("update/grad_norm", "Gradient norm"),
              ("update/kl", "KL to SFT (per token)")]
    tr = [r for r in rows if r.get("train/reward_mean") is not None]
    if not tr:
        return skip("rq22_stability", "no train rows")
    envs = sorted({r["env"] for r in tr})
    fig, axes = plt.subplots(len(envs), len(panels), figsize=(8.5, 1.9 * len(envs)), squeeze=False)
    for i, env in enumerate(envs):
        for c, (k, lab) in enumerate(panels):
            ax = axes[i][c]
            for (m, _), g in group([r for r in tr if r["env"] == env], "method", "run_id").items():
                name, col, ls = METHODS.get(m, (m, "black", "-"))
                ax.plot(*xy(g, "step", k), color=col, ls=ls, lw=0.8, label=name)
            ax.set_xlabel("Step")
            ax.set_ylabel(lab)
            if c == 0:
                ax.set_title(env, loc="left")
                legend(ax)
    save(fig, "rq22_stability")


def per_loop_lines(loops, metric_for_env, stem: str, ylabel) -> None:
    v = [r for r in loops if r["source"] == "val" and r["metric"] == metric_for_env(r["env"])]
    if not v:
        return skip(stem, "no per-loop val rows")
    envs, methods = sorted({r["env"] for r in v}), [m for m in METHODS if m in {r["method"] for r in v}]
    fig, axes = plt.subplots(len(envs), len(methods), figsize=(3.0 * len(methods), 2.3 * len(envs)),
                             squeeze=False, sharey="row")
    for i, env in enumerate(envs):
        for c, m in enumerate(methods):
            ax = axes[i][c]
            for (k,), g in group([r for r in v if r["env"] == env and r["method"] == m], "loop").items():
                pts = group(g, "episodes_seen")
                xs = sorted(x for (x,) in pts)
                ax.plot(xs, [sum(r["value"] for r in pts[(x,)]) / len(pts[(x,)]) for x in xs],
                        color=DEPTH.get(int(k), "black"), lw=1, marker="o", ms=2, label=f"loop {int(k)}")
            ax.set_xlabel("Episodes seen")
            ax.set_ylabel(ylabel(env))
            ax.set_title(f"{env}: {METHODS[m][0]}")
            legend(ax)
    save(fig, stem)


def depth_curves(dep, rq1) -> None:
    t = pooled_by_depth(dep, rq1)
    if not any(r["model"] != "Ouro SFT" for r in t):
        return skip("rq22_depth_curves_before_after", "no post-RL test depth sweep")
    envs = sorted({r["env"] for r in t})
    fig, axes = plt.subplots(1, len(envs), figsize=(3.5 * len(envs), 2.5), squeeze=False)
    style = {"Ouro SFT": (SFT, "-."), "Ouro GRPO": (GRPO, "-"), "Ouro RLTT": (RLTT, "-")}
    for ax, env in zip(axes[0], envs):
        for (name,), g in group([r for r in t if r["env"] == env], "model").items():
            col, ls = style[name]
            g = sorted(g, key=lambda r: r["depth"])
            ax.errorbar([r["depth"] for r in g], [r["success"] for r in g],
                        yerr=[[r["success"] - r["lo"] for r in g], [r["hi"] - r["success"] for r in g]],
                        color=col, ls=ls, marker="o", ms=3, lw=1, capsize=2, label=name)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("Inference depth (loops, gate off)")
        ax.set_ylabel("Test success rate")
        ax.set_title(env)
        legend(ax)
    save(fig, "rq22_depth_curves_before_after")


def main() -> None:
    curves, loops = read_csv(RES / "train_curves.csv"), read_csv(RES / "per_loop_curves.csv")
    learning_curves(curves, read_csv(QWEN_CURVES))
    stability(curves)
    per_loop_lines(loops, lambda e: "acc" if e == "sokoban" else "acc_lb", "rq22_per_loop_accuracy",
                   lambda e: "Readout accuracy" if e == "sokoban" else "Agrees with a correct action")
    per_loop_lines(loops, lambda e: "agree", "rq22_loop_agreement", lambda e: "Agreement with taken action")
    depth_curves(read_csv(RES / "depth_after_rl.csv"), read_csv(RQ1_EVAL))


if __name__ == "__main__":
    main()
