"""Matplotlib charts of the report; each is a separate ``figures/<stem>.{pdf,png}`` (colours: master plan A.4)."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import data as D  # noqa: E402

COL = {"ouro_sft": "#104281", "ouro_grpo": "#EB6834", "ouro_rltt": "#1BAF7A", "qwen_sft": "#A9A8A2", "qwen_grpo": "#52514E"}
STY = {"ouro_grpo": ("-", "o"), "ouro_rltt": ("-", "s"), "qwen_grpo": ("--", "^")}
LOOP = {1: "#86B6EF", 2: "#3987E5", 3: "#256ABF", 4: "#104281"}
INK, MUTED, GRID = "#1d1d1b", "#6b6a66", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#9b9a95", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "axes.titleweight": "bold"})
FULL = 7.0


def save(fig, stem: str) -> None:
    out = D.REPORT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def phases(ax, labels=True) -> None:
    for i, (lo, hi, _) in enumerate(D.PHASES):
        if i % 2:
            ax.axvspan(lo - .5, hi + .5, color="#f3f2ee", zorder=0, lw=0)
    if labels:
        for lo, hi, n in D.PHASES:
            ax.text((lo + hi) / 2, 1.005, {"easy": "easy", "easy + medium": "easy+med", "easy + medium + hard": "+hard"}[n],
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6, color=MUTED)
    ax.set_xlim(0.5, 50.5)
    ax.grid(axis="x", visible=False)


def legend_top(fig, handles, labels, ncol=3, y=1.0):
    fig.legend(handles, labels, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, y), handlelength=2.2)


# ------------------------------------------------------------------ validation curves
def val_curves() -> None:
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.1), sharex=True)
    for ax, key, title in zip(axs, ("", "/easy", "/medium", "/hard"), ("All 300 boards", "Easy (100)", "Medium (100)", "Hard (100)")):
        for m in D.RUNS:
            v = D.val(m)
            x = [r["step"] for r in v]
            n = 100 if key else 300
            y = np.array([r["success_rate" + key] for r in v])
            ci = np.array([D.wilson(p * n, n) for p in y])
            ls, mk = STY[m]
            ax.fill_between(x, ci[:, 0] * 100, ci[:, 1] * 100, color=COL[m], alpha=.10, lw=0)
            ax.plot(x, y * 100, ls=ls, marker=mk, ms=3.2, lw=1.6, color=COL[m], label=D.NAME[m])
        ax.set_title(title)
        ax.set_xlabel("Training step")
        ax.set_xticks(range(0, 51, 10))
        ax.set_ylim(0, None)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Validation success (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=.6)
    legend_top(fig, h, l)
    save(fig, "val_learning_curves")


def val_extra() -> None:
    spec = (("echo_trap_rate", "Stuck repeating (%)", 100), ("per_turn_accuracy", "Correct moves per turn (%)", 100),
            ("reward_mean", "Mean reward", 1), ("turns_mean", "Turns per episode", 1))
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.0), sharex=True)
    for ax, (k, t, s) in zip(axs, spec):
        for m in D.RUNS:
            v = D.val(m)
            ls, mk = STY[m]
            ax.plot([r["step"] for r in v], [r[k] * s for r in v], ls=ls, marker=mk, ms=3.2, lw=1.6, color=COL[m], label=D.NAME[m])
        ax.set_title(t)
        ax.set_xlabel("Training step")
        ax.set_xticks(range(0, 51, 10))
        ax.grid(axis="x", visible=False)
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=.6)
    legend_top(fig, h, l)
    save(fig, "val_behaviour_curves")


# ------------------------------------------------------------------ training curves
def step_panels(stem, spec, ncol, height=1.75, roll=5, log=()) -> None:
    n = len(spec)
    nr = (n + ncol - 1) // ncol
    fig, axs = plt.subplots(nr, ncol, figsize=(FULL, height * nr), sharex=True, squeeze=False)
    for i, (f, title) in enumerate(spec):
        ax = axs[i // ncol][i % ncol]
        for m in D.RUNS:
            t = D.train(m)
            x = [r["step"] for r in t]
            y = [f(r) for r in t]
            ls, _ = STY[m]
            ax.plot(x, y, lw=.7, color=COL[m], alpha=.30)
            ax.plot(x, D.rolling(y, roll), ls=ls, lw=1.6, color=COL[m], label=D.NAME[m])
        if title in log:
            ax.set_yscale("log")
        ax.set_title(title, pad=10)
        phases(ax)
    for j in range(n, nr * ncol):
        axs[j // ncol][j % ncol].set_visible(False)
    for i in range(max(0, n - ncol), n):
        ax = axs[i // ncol][i % ncol]
        ax.set_xlabel("Training step")
        ax.tick_params(labelbottom=True)
    h, l = axs[0][0].get_legend_handles_labels()
    fig.tight_layout(w_pad=.8, h_pad=.8)
    legend_top(fig, h, l)
    save(fig, stem)


def training_loss() -> None:
    step_panels("training_loss", [
        (lambda r: r["update/pg_loss"] + D.BETA * r["update/kl"], "Total loss"),
        (lambda r: r["update/pg_loss"], "Policy-gradient loss"),
        (lambda r: D.BETA * r["update/kl"], r"KL penalty  $\beta\cdot$KL"),
    ], 3, height=2.0)


def training_outcome() -> None:
    step_panels("training_outcome", [
        (lambda r: 100 * r["train/success_rate"], "Success, sampled (%)"), (lambda r: r["train/reward_mean"], "Mean reward"),
        (lambda r: 100 * r["train/per_turn_accuracy"], "Correct moves per turn (%)"), (lambda r: 100 * r["train/echo_trap_rate"], "Stuck repeating (%)"),
        (lambda r: r["train/turns_mean"], "Turns per episode"), (lambda r: 100 * r["train/valid_format_rate"], "Valid answers (%)"),
    ], 3)


def stability() -> None:
    step_panels("training_stability", [
        (lambda r: r["update/grad_norm"], "Gradient norm (clip at 1.0)"), (lambda r: r["update/kl"], "KL to SFT (k3, loop 4)"),
        (lambda r: r["update/entropy"], "Policy entropy (nats)"), (lambda r: r["train/reward_var"], "Reward variance"),
        (lambda r: 100 * r["grpo/zero_var_frac"], "Groups dropped (%)"), (lambda r: r["update/n_tokens"], "Action tokens in the update"),
    ], 3)


def success_by_difficulty_train() -> None:
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.1), sharey=True)
    for ax, df in zip(axs, D.DIFFS):
        for j, m in enumerate(D.RUNS):
            t = [r for r in D.train(m) if r.get(f"train/episodes/{df}")]
            xs, ys, es = [], [], []
            for i, (lo, hi, _) in enumerate(D.PHASES):
                s = [r for r in t if lo <= r["step"] <= hi]
                n = sum(r[f"train/episodes/{df}"] for r in s)
                if n:
                    k = sum(r[f"train/success_rate/{df}"] * r[f"train/episodes/{df}"] for r in s)
                    xs.append(i + (j - 1) * .26)
                    ys.append(100 * k / n)
            ax.bar(xs, ys, .24, color=COL[m], label=D.NAME[m])
            for x, y in zip(xs, ys):
                ax.text(x, y + 1, f"{y:.0f}", ha="center", fontsize=6)
        ax.set_xticks(range(3), ["steps 1-15", "16-35", "36-50"])
        ax.set_title(f"{df.capitalize()} boards")
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-.5, 2.5)
    axs[0].set_ylabel("Training success, sampled (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=.6)
    legend_top(fig, h, l)
    save(fig, "bars_train_success_by_difficulty")


def group_mix() -> Dict[str, Any]:
    """Share of GRPO groups that are all-solved / mixed / all-failed and dropped, per phase."""
    res: Dict[str, Any] = {}
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.1), sharey=True)
    cats = [("mixed", "Mixed (signal: solved vs failed)", "#256ABF"), ("all_solved", "All 8 solved, kept (signal: fewer moves)", "#86B6EF"),
            ("all_failed", "All 8 failed, kept (signal: shaping only)", "#EDA100"), ("dropped", "Dropped (8 equal rewards)", "#cfcec9")]
    for ax, m in zip(axs, D.RUNS):
        g = defaultdict(list)
        for r in D.rollouts(m):
            g[(r["step"], r["group_id"])].append(r)
        cnt = [Counter() for _ in D.PHASES]
        for (st, _), rs in g.items():
            p = next(i for i, (lo, hi, _) in enumerate(D.PHASES) if lo <= st <= hi)
            k = sum(r["success"] for r in rs)
            cnt[p]["dropped" if not rs[0]["kept"] else "mixed" if 0 < k < 8 else "all_solved" if k == 8 else "all_failed"] += 1
        bot = np.zeros(3)
        for key, lab, c in cats:
            v = np.array([100 * cnt[i][key] / sum(cnt[i].values()) for i in range(3)])
            ax.bar(range(3), v, .62, bottom=bot, color=c, label=lab, edgecolor="white", lw=1)
            for i in range(3):
                if v[i] >= 6:
                    ax.text(i, bot[i] + v[i] / 2, f"{v[i]:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if c in ("#256ABF",) else INK)
            bot += v
        res[m] = [dict(c) for c in cnt]
        ax.set_xticks(range(3), ["steps 1-15", "16-35", "36-50"])
        ax.set_title(D.NAME[m])
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Share of groups (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=.6)
    legend_top(fig, h, l, ncol=2)
    save(fig, "bars_group_mix")
    return res


# ------------------------------------------------------------------ RLTT per loop
def rltt_loops() -> None:
    t = D.train("ouro_rltt")
    x = [r["step"] for r in t]
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.05))
    for k in LOOP:
        axs[0].plot(x, D.rolling([r[f"update/weight_loop{k}"] for r in t]), color=LOOP[k], lw=1.6, label=f"Loop {k}")
        axs[1].plot(x, D.rolling([r[f"update/logp_loop{k}"] for r in t]), color=LOOP[k], lw=1.6)
        axs[2].plot(x, D.rolling([r[f"update/entropy_loop{k}"] for r in t]), color=LOOP[k], lw=1.6)
    for ax, ti in zip(axs, ("Loss weight (exit PDF)", "Log-prob of played action", "Entropy (nats)")):
        ax.set_title(ti, pad=10)
        phases(ax)
        ax.set_xlabel("Training step")
    axs[0].set_ylim(0, None)
    pr = [r for r in t if "update/gradfrac_loop1" in r]
    bot = np.zeros(len(pr))
    for k in LOOP:
        v = np.array([100 * r[f"update/gradfrac_loop{k}"] for r in pr])
        axs[3].bar([r["step"] for r in pr], v, 3.6, bottom=bot, color=LOOP[k], edgecolor="white", lw=.6)
        bot += v
    axs[3].set_title("Gradient share (%)", pad=10)
    axs[3].set_xlabel("Training step")
    axs[3].grid(axis="x", visible=False)
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=.6)
    legend_top(fig, h, l, ncol=4)
    save(fig, "rltt_per_loop_training")


def weight_vs_grad() -> None:
    pr = [r for r in D.train("ouro_rltt") if "update/gradfrac_loop1" in r]
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    w = [100 * np.mean([r[f"update/weight_probe_loop{k}"] for r in pr]) for k in LOOP]
    g = [100 * np.mean([r[f"update/gradfrac_loop{k}"] for r in pr]) for k in LOOP]
    xs = np.arange(4)
    ax.bar(xs - .2, w, .37, color="#cfcec9", label="Loss weight")
    ax.bar(xs + .2, g, .37, color=COL["ouro_rltt"], label="Gradient share")
    for x, a, b in zip(xs, w, g):
        ax.text(x - .2, a + 1.5, f"{a:.0f}", ha="center", fontsize=7)
        ax.text(x + .2, b + 1.5, f"{b:.1f}", ha="center", fontsize=7)
    ax.set_xticks(xs, [f"Loop {k}" for k in LOOP])
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 108)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    save(fig, "bars_rltt_weight_vs_gradient")


def loop_readouts() -> None:
    v = {"ouro_sft": D.val("ouro_grpo")[0], "ouro_grpo": D.val("ouro_grpo")[-1], "ouro_rltt": D.val("ouro_rltt")[-1]}
    spec = (("loop/acc_loop", "Readout move is optimal (%)", 100, 4), ("loop/agree_loop", "Agrees with played move (%)", 100, 4),
            ("loop/hdelta_loop", "Change to the next loop", 1, 3))
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.1))
    for ax, (key, t, s, nk) in zip(axs, spec):
        for j, (m, r) in enumerate(v.items()):
            y = [s * r[f"{key}{k}"] for k in range(1, nk + 1)]
            xs = np.arange(nk) + (j - 1) * .27
            ax.bar(xs, y, .25, color=COL[m], label=D.NAME[m])
            for x, yy in zip(xs, y):
                ax.text(x, yy, f"{yy:.0f}" if s == 100 else f"{yy:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=5.8)
        ax.set_xticks(range(nk), [f"Loop {k}" for k in range(1, nk + 1)])
        ax.set_title(t)
        ax.grid(axis="x", visible=False)
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=.6)
    legend_top(fig, h, l)
    save(fig, "bars_loop_readouts")


def loop_readout_curves() -> None:
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.0), sharex=True)
    for k, ax in zip(LOOP, axs):
        for m in ("ouro_grpo", "ouro_rltt"):
            v = D.val(m)
            ls, mk = STY[m]
            ax.plot([r["step"] for r in v], [100 * r[f"loop/acc_loop{k}"] for r in v], ls=ls, marker=mk, ms=3.2, lw=1.6, color=COL[m], label=D.NAME[m])
        ax.set_title(f"Loop {k}")
        ax.set_xlabel("Training step")
        ax.set_xticks(range(0, 51, 10))
        ax.set_ylim(8, 30)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Readout picks an\noptimal move (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=.6)
    legend_top(fig, h, l)
    save(fig, "loop_accuracy_curves")


# ------------------------------------------------------------------ results bars
MODELS = ("qwen_sft", "qwen_grpo", "ouro_sft", "ouro_grpo", "ouro_rltt")


def bars_success(T) -> None:
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.3), gridspec_kw={"width_ratios": [1] * 4})
    for ax, df in zip(axs, ("all",) + D.DIFFS):
        for i, m in enumerate(MODELS):
            s = [r for r in T[m] if df == "all" or r["difficulty"] == df]
            k, n = sum(r["success"] for r in s), len(s)
            lo, hi = D.wilson(k, n)
            p = k / n
            ax.bar(i, 100 * p, .74, color=COL[m], label=D.NAME[m])
            ax.errorbar(i, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color=INK, lw=.9, capsize=2)
            ax.text(i, 100 * hi + 1, f"{100 * p:.0f}", ha="center", fontsize=6.5)
        ax.set_xticks([])
        ax.set_title({"all": "All 300"}.get(df, f"{df.capitalize()} (100)"))
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, None)
    axs[0].set_ylabel("Validation success (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=.6)
    legend_top(fig, h, l, ncol=5)
    save(fig, "bars_val_success")


def forest(rows: List[Dict[str, Any]], stem: str, xlabel: str) -> None:
    fig, ax = plt.subplots(figsize=(5.6, .30 * len(rows) + .7))
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        ax.errorbar(r["diff"] * 100, y, xerr=r["half"] * 100, fmt="o", ms=4.5, lw=1.4, capsize=2.5, color=r["color"])
        ax.text(1.01, y, f"{100 * r['diff']:+.1f} ± {100 * r['half']:.1f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    ax.axvline(0, color=MUTED, lw=.9)
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows][::-1], color=INK)
    ax.set_ylim(-.6, len(rows) - .4)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    save(fig, stem)


def won_lost(P) -> None:
    fig, ax = plt.subplots(figsize=(5.0, 1.9))
    for i, (m, r) in enumerate(P.items()):
        y = len(P) - 1 - i
        ax.barh(y, r["won"], .55, color="#256ABF", label="Newly solved" if not i else None)
        ax.barh(y, -r["lost"], .55, color="#E34948", label="Newly failed" if not i else None)
        ax.text(r["won"] + .5, y, f"+{r['won']}", va="center", fontsize=7)
        ax.text(-r["lost"] - .5, y, f"−{r['lost']}", va="center", ha="right", fontsize=7)
    mx = max(max(r["won"], r["lost"]) for r in P.values()) + 6
    ax.set_xlim(-mx, mx)
    ax.axvline(0, color=MUTED, lw=.9)
    ax.set_yticks(range(len(P)), [D.NAME[m] for m in P][::-1], color=INK)
    ax.set_xlabel("Boards out of 300, after training vs. the SFT start")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2)
    save(fig, "bars_boards_won_lost")


def failures(F) -> None:
    cols = {"solved": "#1BAF7A", "deadlock": "#E34948", "repeat": "#EDA100", "cycle": "#6250D6", "out_of_moves": "#cfcec9"}
    labs = {"solved": "Solved", "deadlock": "Deadlock", "repeat": "Repeats one move 4+ times", "cycle": "Walks in circles", "out_of_moves": "Other: ran out of moves"}
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.5), sharey=True)
    for ax, df in zip(axs, ("all",) + D.DIFFS):
        bot = np.zeros(len(MODELS))
        for k in cols:
            v = np.array([100 * F[m][df][k] / sum(F[m][df].values()) for m in MODELS])
            ax.bar(range(len(MODELS)), v, .78, bottom=bot, color=cols[k], edgecolor="white", lw=.8, label=labs[k])
            for i, a in enumerate(v):
                if a >= 7:
                    ax.text(i, bot[i] + a / 2, f"{a:.0f}", ha="center", va="center", fontsize=5.8, color="white" if k in ("deadlock", "cycle") else INK)
            bot += v
        ax.set_xticks(range(len(MODELS)), [D.NAME[m].replace(" ", "\n") for m in MODELS], fontsize=5.6)
        ax.set_title({"all": "All 300"}.get(df, f"{df.capitalize()} (100)"))
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Validation episodes (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=.5)
    legend_top(fig, h, l, ncol=5)
    save(fig, "bars_failure_modes")


def behaviour(B) -> None:
    spec = (("ineffective", "Moves that do nothing (%)"), ("echo", "Episodes stuck (%)"), ("deadlock", "Episodes in deadlock (%)"),
            ("extra", "Extra moves if solved"))
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.0))
    for ax, (k, t) in zip(axs, spec):
        for i, m in enumerate(MODELS):
            y = B[m][k]
            ax.bar(i, y, .74, color=COL[m], label=D.NAME[m])
            ax.text(i, y, f"{y:.2f}" if k == "extra" else f"{y:.1f}", ha="center", va="bottom", fontsize=6)
        ax.set_xticks([])
        ax.set_title(t, fontsize=7.5)
        ax.grid(axis="x", visible=False)
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=.6)
    legend_top(fig, h, l, ncol=5)
    save(fig, "bars_val_behaviour")


def turn_types(TT) -> None:
    kinds = ("planning", "dependency", "routine", "recovery")
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.0), sharey=True)
    for ax, k in zip(axs, kinds):
        for i, m in enumerate(MODELS):
            c, n = TT[m][k]
            lo, hi = D.wilson(c, n)
            p = c / n
            ax.bar(i, 100 * p, .74, color=COL[m], label=D.NAME[m])
            ax.errorbar(i, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color=INK, lw=.8, capsize=1.6)
            ax.text(i, 100 * hi + 1.5, f"{100 * p:.0f}", ha="center", fontsize=6)
        ax.set_title(k.capitalize())
        ax.set_xticks([])
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Optimal moves (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=.5)
    legend_top(fig, h, l, ncol=5)
    save(fig, "bars_turn_type_accuracy")


def by_length(T) -> None:
    bins = ((1, 3), (4, 6), (7, 9), (10, 20))
    fig, ax = plt.subplots(figsize=(4.6, 2.2))
    for i, m in enumerate(MODELS):
        for j, (lo, hi) in enumerate(bins):
            s = [r for r in T[m] if lo <= r["optimal_len"] <= hi]
            if not s:
                continue
            y = 100 * sum(r["success"] for r in s) / len(s)
            x = j + (i - 2) * .165
            ax.bar(x, y, .155, color=COL[m], label=D.NAME[m] if not j else None)
            ax.text(x, y + .6, f"{y:.0f}", ha="center", fontsize=5)
    ns = [sum(lo <= r["optimal_len"] <= hi for r in T["ouro_sft"]) for lo, hi in bins]
    ax.set_xticks(range(len(bins)), [f"{lo}-{hi}\n(n={n})" for (lo, hi), n in zip(bins, ns)])
    ax.set_xlabel("Shortest solution length (moves)")
    ax.set_ylabel("Validation success (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=1, loc="upper right")
    save(fig, "bars_success_by_solution_length")


def compute() -> None:
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.0))
    import json
    for i, m in enumerate(D.RUNS):
        t = D.train(m)
        w = json.loads((D.RUNS[m] / "summary.json").read_text())["wall_clock_h"]
        roll, upd = sum(r["rollout_s"] for r in t) / 3600, sum(r["update_s"] for r in t) / 3600
        vals = (w, max(r["gpu_mem_peak_gb"] for r in t), sum(r["step_s"] for r in t) / 60 / len(t), 100 * roll / (roll + upd))
        for ax, v in zip(axs, vals):
            ax.bar(i, v, .66, color=COL[m], label=D.NAME[m])
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)
    for ax, t in zip(axs, ("Wall clock (h)", "Peak GPU memory (GB)", "Minutes per step", "Share of step in rollouts (%)")):
        ax.set_title(t, fontsize=7.5)
        ax.set_xticks([])
        ax.grid(axis="x", visible=False)
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=.6)
    legend_top(fig, h, l)
    save(fig, "bars_compute")


def paired_train() -> Dict[str, Any]:
    """RLTT minus GRPO per training board (same boards, 8 sampled attempts each)."""
    G, R = D.rollouts("ouro_grpo"), D.rollouts("ouro_rltt")
    out: Dict[str, Any] = {}
    fig, axs = plt.subplots(1, 2, figsize=(FULL * .86, 1.9))
    for ax, (key, f, t) in zip(axs, (("success", lambda r: r["success"], "Success"), ("echo", lambda r: D.is_echo(r["actions"]), "Stuck repeating"))):
        for i, (lo, hi, _) in enumerate(D.PHASES):
            g = defaultdict(lambda: [0, 0])
            for a, b in zip(G, R):
                if a["instance_id"] != b["instance_id"] or a["group_id"] != b["group_id"]:
                    raise ValueError("runs are not aligned")
                if lo <= a["step"] <= hi:
                    g[a["group_id"]][0] += f(a)
                    g[a["group_id"]][1] += f(b)
            mu, h = D.cluster_mean([(y - x) / 8 for x, y in g.values()])
            out[f"{key}_{i}"] = (mu, h, len(g))
            ax.errorbar(i, 100 * mu, yerr=100 * h, fmt="s", ms=4.5, lw=1.4, capsize=3, color=COL["ouro_rltt"])
            ax.text(i + .08, 100 * mu, f"{100 * mu:+.1f}", fontsize=7, va="center")
        ax.axhline(0, color=MUTED, lw=.9)
        ax.set_xticks(range(3), ["steps 1-15", "16-35", "36-50"])
        ax.set_xlim(-.5, 2.6)
        ax.set_title(f"{t}: RLTT − GRPO (points)")
        ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.2)
    save(fig, "paired_train_rltt_minus_grpo")
    return out
