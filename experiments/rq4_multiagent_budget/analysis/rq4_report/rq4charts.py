"""Matplotlib charts of the RQ4 report -> figures/<stem>.{svg,pdf,png} (vector svg/pdf), RQ3 report style."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import rq4data as D  # noqa: E402

INK, MUTED, GRID = "#1d1d1b", "#6b6a66", "#e4e3df"
BB = {"base": "#A9A8A2", "sft": "#104281", "rl": "#EB6834"}
ROLE_COL = {"planner": "#1BAF7A", "executor": "#EB6834", "validator": "#9b59b6", "single": "#52514E"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#9b9a95", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.titleweight": "bold", "font.family": "DejaVu Sans"})
FULL = 7.0
# label offsets (points) for the conditions plot, to keep nearby labels apart
OFFSETS = {"RQ3 controller": (-62, 4), "d=3": (5, -9), "d=2": (-18, 6), "P2/E2/V2": (4, 6), "P3/E1/V3": (4, -9),
           "P4/E1/V2": (4, 3), "noval P3/E1": (4, -9)}


def save(fig, stem: str) -> None:
    out = D.REPORT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def probe_validator(P: Dict[str, List[Dict[str, Any]]], stem: str = "probe_validator") -> None:
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.4))
    for tag, rows in P.items():
        d = [r["depth"] for r in rows]
        axs[0].plot(d, [r["balanced_accuracy"] for r in rows], "-o", ms=3.5, color=BB[tag], label=D.BACKBONE_NAMES[tag])
        axs[1].plot(d, [r["approve_good"] for r in rows], "-o", ms=3.5, color=BB[tag])
        axs[2].plot(d, [r["reject_bad"] for r in rows], "-o", ms=3.5, color=BB[tag])
    axs[0].axhline(0.5, color=MUTED, ls="--", lw=0.9)
    axs[0].text(4.05, 0.5, "chance", fontsize=6.5, color=MUTED, va="center")
    for ax, t in zip(axs, ("balanced accuracy", "approves good moves", "rejects bad moves")):
        ax.set_title(t)
        ax.set_xlabel("validator depth d")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_ylim(-0.03, 1.03)
    axs[0].legend(loc="upper left", fontsize=6.3)
    fig.tight_layout()
    save(fig, stem)


def probe_planner(P: Dict[str, List[Dict[str, Any]]], ref: List[float], stem: str = "probe_planner") -> None:
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.4))
    for tag, rows in P.items():
        d = [r["depth"] for r in rows]
        axs[0].plot(d, [r["parse_rate"] for r in rows], "-o", ms=3.5, color=BB[tag], label=D.BACKBONE_NAMES[tag])
        axs[1].plot(d, [r["mean_len"] for r in rows], "-o", ms=3.5, color=BB[tag])
        axs[2].plot(d, [r["first_ok"] for r in rows], "-o", ms=3.5, color=BB[tag])
    axs[2].plot([1, 2, 3, 4], ref, "--s", ms=3, color=MUTED, lw=1, label="SFT executor's own move")
    for ax, t, top in zip(axs, ("plan parsed", "mean plan length (moves)", "first planned move optimal"), (1.03, 3.1, 1.03)):
        ax.set_title(t)
        ax.set_xlabel("planner depth d")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_ylim(-0.03, top)
    axs[0].legend(loc="upper left", fontsize=6.3)
    axs[2].legend(loc="upper left", fontsize=6.3)
    fig.tight_layout()
    save(fig, stem)


def conditions(points: List[Tuple[str, str, float, float, float, float, float]], curve: List[Tuple[float, float, float]],
               stem: str = "conditions_vs_compute") -> None:
    """points: (label, kind, C, FLOPs_T, success, lo, hi); curve: RQ3 fixed d=1..4 on the same boards (C, F, s)."""
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.8))
    for ax, j, xl in ((axs[0], 0, "mean C_compute (all role turns)"), (axs[1], 1, "TFLOPs per episode")):
        ax.plot([c[j] for c in curve], [c[2] for c in curve], "-o", color="#52514E", ms=3, lw=1.1, label="single agent, fixed d=1..4 (RQ3 run)")
        for lab, kind, C, F, s, lo, hi in points:
            col = {"team": "#9b59b6", "noval": "#1BAF7A", "single": "#EB6834"}[kind]
            mk = {"team": "s", "noval": "^", "single": "o"}[kind]
            x = C if j == 0 else F
            ax.errorbar([x], [s], yerr=[[s - lo], [hi - s]], fmt="none", ecolor=col, elinewidth=.8, capsize=2, alpha=.7)
            ax.scatter([x], [s], marker=mk, s=30, color=col, zorder=3)
            dx, dy = OFFSETS.get(lab, (4, 3))
            ax.annotate(lab, (x, s), xytext=(dx, dy), textcoords="offset points", fontsize=5.8, color=col)
        ax.set_xlabel(xl)
        ax.set_ylabel("test success (300 boards)")
        ax.set_ylim(-0.02, 0.4)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
    fig.tight_layout()
    save(fig, stem)


def role_allocation(R: List[Tuple[str, Dict[str, float], Dict[str, float]]], stem: str = "role_allocation") -> None:
    """R: (condition label, {role: budget share}, {role: mean depth})."""
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.4))
    y = np.arange(len(R))
    left = np.zeros(len(R))
    for role in ("planner", "executor", "validator"):
        v = np.array([r[1].get(role, 0) or 0 for r in R])
        axs[0].barh(y, v, left=left, color=ROLE_COL[role], label=role)
        for i, (vi, li) in enumerate(zip(v, left)):
            if vi > .06:
                axs[0].text(li + vi / 2, i, f"{100 * vi:.0f}%", ha="center", va="center", fontsize=6, color="white")
        left += v
    axs[0].set_yticks(y, [r[0] for r in R])
    axs[0].set_xlim(0, 1)
    axs[0].set_title("share of the depth-weighted cost")
    axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=6.3)
    w = 0.25
    for k, role in enumerate(("planner", "executor", "validator")):
        axs[1].barh(y + (k - 1) * w, [r[2].get(role) or 0 for r in R], w * .9, color=ROLE_COL[role])
    axs[1].set_yticks(y, ["" for _ in R])
    axs[1].set_xlim(0, 4.2)
    axs[1].set_title("mean depth per role turn")
    fig.tight_layout()
    save(fig, stem)


def ablation(B: List[Tuple[str, str, float, float, float]], stem: str = "ablation_backbones") -> None:
    """B: (label, colour key, success, lo, hi)."""
    fig, ax = plt.subplots(figsize=(FULL, 2.4))
    x = np.arange(len(B))
    for i, (lab, key, s, lo, hi) in enumerate(B):
        ax.bar(i, s, 0.7, color=BB.get(key, "#9b59b6"), alpha=.85)
        ax.errorbar([i], [s], yerr=[[s - lo], [hi - s]], fmt="none", ecolor=INK, elinewidth=.8, capsize=2)
        ax.text(i, hi + .01, f"{100 * s:.1f}%", ha="center", fontsize=6.3, color=INK)
    ax.set_xticks(x, [b[0] for b in B], fontsize=6.3)
    ax.set_ylabel("test success (300 boards)")
    ax.set_ylim(0, max(b[4] for b in B) + 0.06)
    fig.tight_layout()
    save(fig, stem)


def depth_timeline(T: List[Tuple[str, Dict[str, List[float]]]], stem: str = "depth_timeline") -> None:
    """T: (condition label, {role: mean depth by env turn})."""
    fig, axs = plt.subplots(1, len(T), figsize=(FULL, 2.2), sharey=True)
    for ax, (lab, d) in zip(np.atleast_1d(axs), T):
        for role, ys in d.items():
            ax.plot(range(len(ys)), ys, "-o", ms=2.5, lw=1.1, color=ROLE_COL[role], label=role)
        ax.set_title(lab, fontsize=7.5)
        ax.set_xlabel("environment step")
        ax.set_ylim(0.8, 4.2)
    np.atleast_1d(axs)[0].set_ylabel("mean depth (budget cap → d=1)")
    np.atleast_1d(axs)[0].legend(fontsize=6.3)
    fig.tight_layout()
    save(fig, stem)
