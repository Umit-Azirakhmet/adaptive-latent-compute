"""Matplotlib charts of the RQ3 report; each is saved as figures/<stem>.{svg,pdf,png} (svg/pdf are vector)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import rq3data as D  # noqa: E402

INK, MUTED, GRID = "#1d1d1b", "#6b6a66", "#e4e3df"
DEPTH = {1: "#86B6EF", 2: "#3987E5", 3: "#256ABF", 4: "#104281"}
FAM = {"fixed": "#52514E", "gate": "#A9A8A2", "oracle": "#c4322f", "sup": "#1BAF7A", "rl": "#EB6834", "rl_turn": "#9b59b6",
       "unc": "#b26a00"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#9b9a95", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.titleweight": "bold", "font.family": "DejaVu Sans"})
FULL = 7.0


def save(fig, stem: str) -> None:
    out = D.REPORT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _pt(ax, x, y, lo, hi, fam, label, marker="o", hollow=False, size=34, ann=None, dx=0.0, dy=0.0):
    c = FAM[fam]
    ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt="none", ecolor=c, elinewidth=0.8, capsize=2, alpha=.7, zorder=2)
    ax.scatter([x], [y], s=size, marker=marker, facecolors="white" if hollow else c, edgecolors=c, linewidths=1.2, zorder=3,
               label=label)
    if ann:
        ax.annotate(ann, (x, y), xytext=(4 + dx, 3 + dy), textcoords="offset points", fontsize=6.3, color=c)


def pareto(P: List[Dict[str, Any]], stem: str = "pareto_sokoban") -> None:
    """P: dicts with keys name, fam, kind (argmax/sample/point/curve), C, F (TFLOPs/episode), s, lo, hi, short."""
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 3.0))
    for ax, key, xl in ((axs[0], "C", "mean C_compute (fraction of depth-4 cost, generated tokens)"),
                        (axs[1], "F", "TFLOPs per episode (prefill + generation, incl. controller)")):
        fx = [p for p in P if p["fam"] == "fixed"]
        fx.sort(key=lambda p: p[key])
        ax.plot([p[key] for p in fx], [p["s"] for p in fx], "-", color=FAM["fixed"], lw=1.2, zorder=1)
        seen = set()
        for p in P:
            lab = {"fixed": "fixed depth", "gate": "exit gate", "oracle": "oracle (not deployable)", "sup": "supervised MLP",
                   "rl": "RL controller (argmax)", "rl_turn": "RL, per-turn credit"}[p["fam"]]
            if p.get("kind") == "sample":
                lab = lab.replace("(argmax)", "(sampled)") if p["fam"] == "rl" else lab + " (sampled)"
            show = lab not in seen
            seen.add(lab)
            mk = {"fixed": "o", "gate": "s", "oracle": "*", "sup": "D", "rl": "o", "rl_turn": "v"}[p["fam"]]
            _pt(ax, p[key], p["s"], p["lo"], p["hi"], p["fam"], lab if show else None, mk, p.get("kind") == "sample",
                90 if p["fam"] == "oracle" else 34, p.get("short") if key == "C" else p.get("short_f"), *p.get("off", (0, 0)))
        ax.set_xlabel(xl)
        ax.set_ylabel("test success (900 boards)")
        ax.set_ylim(-0.02, 0.62)
    axs[0].set_xlim(0.2, 1.05)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, stem)


def pareto_by_difficulty(P: Dict[str, Dict[str, Tuple[float, float, str, str]]], stem: str = "pareto_by_difficulty") -> None:
    """P[diff][name] = (C, success, fam, kind)."""
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.3), sharey=False)
    for ax, d in zip(axs, D.DIFFS):
        pts = P[d]
        fx = sorted((v for v in pts.values() if v[2] == "fixed"), key=lambda v: v[0])
        ax.plot([v[0] for v in fx], [v[1] for v in fx], "-o", color=FAM["fixed"], ms=3, lw=1.1, label="fixed depth")
        for name, (c, s, fam, kind) in pts.items():
            if fam == "fixed":
                continue
            mk = {"gate": "s", "oracle": "*", "sup": "D", "rl": "o", "rl_turn": "v"}[fam]
            ax.scatter([c], [s], marker=mk, s=60 if fam == "oracle" else 22, facecolors="white" if kind == "sample" else FAM[fam],
                       edgecolors=FAM[fam], linewidths=1.0, zorder=3)
        ax.set_title(f"{d} (300 boards)")
        ax.set_xlabel("C_compute")
        ax.set_xlim(0.2, 1.05)
    axs[0].set_ylabel("test success")
    fig.tight_layout()
    save(fig, stem)


def state_level(S: List[Tuple[str, str, float, float]], stem: str = "state_level_sokoban") -> None:
    """S: (label, fam, C_compute, accuracy) on the 7,805 Sokoban test states."""
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    fx = sorted([s for s in S if s[1] == "fixed"], key=lambda s: s[2])
    ax.plot([s[2] for s in fx], [s[3] for s in fx], "-o", color=FAM["fixed"], ms=3.5, lw=1.2, label="fixed depth")
    seen = set()
    for lab, fam, c, a in S:
        if fam == "fixed":
            continue
        name = {"gate": "exit gate", "oracle": "oracle", "sup": "supervised MLP", "rl": "RL controller", "rl_turn": "RL, per-turn credit",
                "unc": "uncertainty rule"}[fam]
        mk = {"gate": "s", "oracle": "*", "sup": "D", "rl": "o", "rl_turn": "v", "unc": "^"}[fam]
        ax.scatter([c], [a], marker=mk, s=70 if fam == "oracle" else 24, color=FAM[fam], zorder=3, label=None if name in seen else name)
        seen.add(name)
    ax.set_xlabel("C_compute (token-weighted, test states)")
    ax.set_ylabel("per-turn accuracy (strict checker)")
    ax.legend(loc="lower right", fontsize=6.5)
    fig.tight_layout()
    save(fig, stem)


def training_curves(runs: List[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]], stem: str = "training_curves") -> None:
    n = len(runs)
    fig, axs = plt.subplots(2, n, figsize=(FULL * 1.15, 3.6), sharex=True, sharey="row")
    for j, (title, tl, vl) in enumerate(runs):
        x = [r["step"] for r in tl]
        ys = np.array([[r[f"frac_d{k}"] for r in tl] for k in (1, 2, 3, 4)])
        axs[0, j].stackplot(x, ys, colors=[DEPTH[k] for k in (1, 2, 3, 4)], labels=[f"d={k}" for k in (1, 2, 3, 4)], lw=0)
        axs[0, j].set_title(title, fontsize=7)
        axs[0, j].set_ylim(0, 1)
        vx = [r["step"] for r in vl]
        axs[1, j].plot(vx, [r["val/success"] for r in vl], "-o", color=FAM["rl"], ms=3, lw=1.1, label="val success (argmax)")
        axs[1, j].plot(vx, [r["val/C_compute"] for r in vl], "--s", color=MUTED, ms=2.5, lw=1.0, label="val C_compute (argmax)")
        best = [r for r in vl if r.get("val/new_best")]
        if best:
            b = max(best, key=lambda r: r["val/score"])
            axs[1, j].scatter([b["step"]], [b["val/success"]], s=70, facecolors="none", edgecolors=INK, lw=1.0, zorder=4)
        axs[1, j].set_xlabel("step")
        axs[1, j].set_ylim(0, 1.05)
    axs[0, 0].set_ylabel("share of training turns")
    axs[1, 0].set_ylabel("validation (96 boards)")
    h0, l0 = axs[0, 0].get_legend_handles_labels()
    h1, l1 = axs[1, 0].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, stem)


def collapse_mechanism(rows: List[Tuple[int, float, float]], stem: str = "collapse_mechanism") -> None:
    """rows: (turn index, median within-group std of G_t, share of cells with a solved episode still alive)."""
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    t = [r[0] for r in rows]
    ax.bar(t, [r[1] for r in rows], color="#9b59b6", alpha=.8, label="median std of return-to-go G_t (left)")
    ax.set_xlabel("turn index t")
    ax.set_ylabel("median within-group std of G_t")
    ax2 = ax.twinx()
    ax2.plot(t, [r[2] for r in rows], "-o", color=INK, ms=3, lw=1.1, label="cells with a solved episode (right)")
    ax2.set_ylabel("share of (group, t) cells")
    ax2.set_ylim(0, 1)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.3)
    fig.tight_layout()
    save(fig, stem)


def depth_by_turn_type(B: List[Tuple[str, str, Dict[str, float]]], stem: str = "depth_by_turn_type") -> None:
    """B: (label, fam, {turn_type: mean depth})."""
    fig, ax = plt.subplots(figsize=(FULL, 2.4))
    w = 0.8 / len(B)
    x = np.arange(len(D.TURN_TYPES))
    for i, (lab, fam, d) in enumerate(B):
        ys = [d.get(t) or 0 for t in D.TURN_TYPES]
        bars = ax.bar(x + (i - (len(B) - 1) / 2) * w, ys, w * .92, color=FAM[fam], alpha=.35 + .65 * (i + 1) / len(B), label=lab)
        for b_, v in zip(bars, ys):
            ax.text(b_.get_x() + b_.get_width() / 2, v + .04, f"{v:.2f}", ha="center", fontsize=5.6, color=MUTED)
    ax.set_xticks(x, D.TURN_TYPES)
    ax.set_ylabel("mean chosen depth")
    ax.set_ylim(0, 4.3)
    ax.legend(ncol=len(B), loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=6.3)
    fig.tight_layout()
    save(fig, stem)


def depth_by_turn_index(L: List[Tuple[str, str, List[float]]], stem: str = "depth_by_turn_index") -> None:
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    for lab, fam, ys in L:
        ax.plot(range(len(ys)), ys, "-o", ms=2.5, lw=1.1, color=FAM[fam], label=lab, alpha=.95 if "0.2" in lab or fam != "rl" else .6)
    ax.set_xlabel("turn index (episode-level, test)")
    ax.set_ylabel("mean depth")
    ax.set_ylim(0.9, 4.1)
    ax.legend(fontsize=6.2)
    fig.tight_layout()
    save(fig, stem)


def chosen_vs_oracle(M: List[Tuple[str, np.ndarray]], stem: str = "chosen_vs_oracle") -> None:
    """M: (title, 4×5 count matrix: rows chosen depth 1..4, columns oracle depth 1..4, none)."""
    fig, axs = plt.subplots(1, len(M), figsize=(FULL, 2.3))
    for ax, (title, m) in zip(np.atleast_1d(axs), M):
        col = m / np.maximum(m.sum(0, keepdims=True), 1)
        ax.imshow(col, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{100 * col[i, j]:.0f}", ha="center", va="center", fontsize=6, color="white" if col[i, j] > .5 else INK)
        ax.set_xticks(range(5), ["1", "2", "3", "4", "none"])
        ax.set_yticks(range(4), ["1", "2", "3", "4"])
        ax.set_xlabel("oracle depth")
        ax.set_title(title, fontsize=7)
        ax.grid(False)
    np.atleast_1d(axs)[0].set_ylabel("chosen depth (% of column)")
    fig.tight_layout()
    save(fig, stem)


def brain_alignment(cat: List[Tuple[str, str, List[float]]], diff: List[Tuple[str, str, List[float]]], stem: str = "brain_alignment") -> None:
    """(a) mean chosen depth by oracle category on test states; (b) mean depth by board difficulty (episodes)."""
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.5))
    cats = ["trivial\n(d=1 ok)", "d=2", "d=3", "d=4", "hopeless\n(none)"]
    for lab, fam, ys in cat:
        axs[0].plot(range(5), ys, "-o", ms=3, lw=1.1, color=FAM[fam], label=lab)
    axs[0].set_xticks(range(5), cats, fontsize=6.5)
    axs[0].set_ylabel("mean chosen depth")
    axs[0].set_title("(a) by state difficulty (oracle depth, 7,805 test states)", fontsize=7.5)
    axs[0].legend(fontsize=6)
    for lab, fam, ys in diff:
        axs[1].plot(range(3), ys, "-o", ms=3, lw=1.1, color=FAM[fam], label=lab)
    axs[1].set_xticks(range(3), D.DIFFS)
    axs[1].set_title("(b) by board difficulty (test episodes)", fontsize=7.5)
    for ax in axs:
        ax.set_ylim(0.9, 4.1)
    fig.tight_layout()
    save(fig, stem)


def seeds(V: List[Tuple[str, str, List[Dict[str, Any]]]], stem: str = "seeds_val") -> None:
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.3))
    for lab, color, vl in V:
        x = [r["step"] for r in vl]
        axs[0].plot(x, [r["val/success"] for r in vl], "-o", ms=3, color=color, label=lab)
        axs[1].plot(x, [r["val/C_compute"] for r in vl], "-o", ms=3, color=color, label=lab)
    axs[0].set_ylabel("val success (argmax)")
    axs[1].set_ylabel("val C_compute (argmax)")
    for ax in axs:
        ax.set_xlabel("step")
    axs[0].legend(fontsize=6.3)
    fig.tight_layout()
    save(fig, stem)
