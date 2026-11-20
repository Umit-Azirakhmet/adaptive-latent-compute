#!/usr/bin/env python3
"""RQ1 figures (RQ1_depth_sweep.md §9 stems). Same style as Stage 0–1.

    python experiments/rq1_depth_sweep/analysis/make_figures.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RES = HERE.parent / "results"
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

# Stage 0–1 colours / rcParams
OURO = {1: "#86B6EF", 2: "#3987E5", 3: "#256ABF", 4: "#104281"}
QWEN = "#52514E"
GATE = {0.3: "#f4a261", 0.5: "#e76f51", 0.7: "#d62828", 0.9: "#9b2226"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "lines.linewidth": 1.6, "savefig.bbox": "tight", "pdf.fonttype": 42})


def save(fig, name: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print("figure", name)
    return FIG / f"{name}.png"


def _csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(x) -> Optional[float]:
    if x in (None, ""):
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fig_success_vs_depth(episodes: Optional[List[Dict[str, Any]]] = None) -> None:
    episodes = episodes if episodes is not None else _csv(RES / "episode_summary.csv")
    # Filter interactive / sokoban, unconstrained
    rows = [r for r in episodes if r.get("metric_family") != "nestful_official"
            and str(r.get("constrained", "False")).lower() in ("false", "0", "")]
    envs = sorted({(r["env"], r["difficulty"]) for r in rows})
    if not envs:
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        ax.set_title("success vs depth (no data)")
        save(fig, "rq1_success_vs_depth")
        return
    n = len(envs)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.4 * nrows), squeeze=False)
    for ax, (env, diff) in zip(axes.ravel(), envs):
        sub = [r for r in rows if r["env"] == env and r["difficulty"] == diff]
        xs, ys, ylo, yhi = [], [], [], []
        for d in (1, 2, 3, 4):
            match = [r for r in sub if r.get("condition") == f"ouro_d{d}"]
            if not match:
                continue
            r = match[0]
            xs.append(d)
            ys.append(_f(r["success_rate"]) or 0.0)
            ylo.append(_f(r.get("success_ci95_lo")) or ys[-1])
            yhi.append(_f(r.get("success_ci95_hi")) or ys[-1])
        if xs:
            ax.errorbar(xs, ys, yerr=[[y - a for y, a in zip(ys, ylo)], [b - y for y, b in zip(ys, yhi)]],
                        color=OURO[4], marker="o", ms=4, capsize=2, label="Ouro")
            for x, y in zip(xs, ys):
                ax.plot([x], [y], "o", color=OURO[x], ms=5, zorder=3)
        q = [r for r in sub if r.get("condition") == "qwen"]
        if q and _f(q[0].get("success_rate")) is not None:
            ax.axhline(_f(q[0]["success_rate"]), color=QWEN, ls="--", lw=1.2, label="Qwen")
        ax.set_title(f"{env} / {diff}")
        ax.set_xlabel("depth d")
        ax.set_ylabel("success")
        ax.set_ylim(0, 1)
        ax.set_xticks([1, 2, 3, 4])
        ax.legend(frameon=False, loc="best")
    for ax in axes.ravel()[len(envs):]:
        ax.axis("off")
    save(fig, "rq1_success_vs_depth")


def fig_format_validity(episodes: Optional[List[Dict[str, Any]]] = None) -> None:
    episodes = episodes if episodes is not None else _csv(RES / "episode_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    for ax, constrained, title in (
        (axes[0], False, "Unconstrained"),
        (axes[1], True, "Constrained"),
    ):
        rows = [r for r in episodes
                if r.get("metric_family") != "nestful_official"
                and (str(r.get("constrained", "False")).lower() in ("true", "1")) == constrained
                and r.get("condition", "").startswith("ouro_d")]
        by_env: Dict[str, Dict[int, float]] = defaultdict(dict)
        for r in rows:
            d = int(r.get("depth") or r["condition"].split("_d")[-1].split("_")[0])
            v = _f(r.get("valid_format_rate"))
            if v is not None:
                by_env[r["env"]][d] = v
        for i, (env, pts) in enumerate(sorted(by_env.items())):
            xs = sorted(pts)
            ax.plot(xs, [pts[x] for x in xs], marker="o", ms=4, label=env,
                    color=list(OURO.values())[i % 4])
        ax.set_title(title)
        ax.set_xlabel("depth d")
        ax.set_ylabel("valid-format rate")
        ax.set_ylim(0, 1.05)
        ax.set_xticks([1, 2, 3, 4])
        ax.legend(frameon=False)
    save(fig, "rq1_format_validity_vs_depth")


def fig_turn_accuracy_by_type(turns_summary: Optional[List[Dict[str, Any]]] = None) -> None:
    turns_summary = turns_summary if turns_summary is not None else _csv(RES / "turn_type_summary.csv")
    envs = sorted({r["env"] for r in turns_summary}) or ["sokoban", "nestful"]
    fig, axes = plt.subplots(1, len(envs), figsize=(3.5 * len(envs), 2.6), squeeze=False)
    types = ["planning", "dependency", "routine", "recovery"]
    colors = {"planning": "#264653", "dependency": "#2a9d8f", "routine": "#e9c46a", "recovery": "#e76f51"}
    for ax, env in zip(axes[0], envs):
        for tt in types:
            xs, ys = [], []
            for d in (1, 2, 3, 4):
                match = [r for r in turns_summary
                         if r["env"] == env and r["turn_type"] == tt and r["condition"] == f"ouro_d{d}"]
                if match and _f(match[0].get("accuracy")) is not None:
                    xs.append(d)
                    ys.append(_f(match[0]["accuracy"]))
            if xs:
                ax.plot(xs, ys, marker="o", ms=4, color=colors[tt], label=tt)
        q = [r for r in turns_summary if r["env"] == env and r["condition"] == "qwen"]
        # mean qwen across types as dashed refs per type already plotted; skip
        ax.set_title(env)
        ax.set_xlabel("depth d")
        ax.set_ylabel("per-turn accuracy")
        ax.set_ylim(0, 1)
        ax.set_xticks([1, 2, 3, 4])
        ax.legend(frameon=False, fontsize=6)
    save(fig, "rq1_turn_accuracy_by_type")


def fig_gain_by_turn_type(turns_path: Optional[Path] = None) -> None:
    """Gain d=1→4 and d=2→4 by turn type / difficulty / position from raw turns."""
    path = turns_path or (ROOT / "outputs/rq1_depth_sweep/rq1_turns.jsonl")
    if not path.exists():
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        ax.set_title("gain (no turns)")
        save(fig, "rq1_gain_by_turn_type")
        return
    by: Dict[Tuple[str, str, str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    # key: (env, facet_kind, facet_val, cond) -> corrects
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        if t.get("condition") not in ("ouro_d1", "ouro_d2", "ouro_d4"):
            continue
        for facet, val in (("turn_type", t["turn_type"]), ("difficulty", t["difficulty"]),
                           ("position", t["position"])):
            by[(t["env"], facet, val, t["condition"])]["c"].append(1.0 if t["correct"] else 0.0)

    import statistics as stats
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.6))
    for ax, facet in zip(axes, ("turn_type", "difficulty", "position")):
        # Collect labels
        labels = sorted({k[2] for k in by if k[1] == facet})
        x = range(len(labels))
        g14, g24 = [], []
        for lab in labels:
            def mean_for(env_all, cond):
                xs = []
                for env in sorted({k[0] for k in by}):
                    xs.extend(by[(env, facet, lab, cond)]["c"])
                return stats.mean(xs) if xs else None
            a1, a2, a4 = mean_for(None, "ouro_d1"), mean_for(None, "ouro_d2"), mean_for(None, "ouro_d4")
            g14.append((a4 - a1) if a1 is not None and a4 is not None else 0.0)
            g24.append((a4 - a2) if a2 is not None and a4 is not None else 0.0)
        w = 0.35
        ax.bar([i - w / 2 for i in x], g14, width=w, color=OURO[1], label="d4−d1")
        ax.bar([i + w / 2 for i in x], g24, width=w, color=OURO[4], label="d4−d2")
        ax.axhline(0, color="#999", lw=0.6)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_title(f"gain by {facet}")
        ax.set_ylabel("accuracy gain")
        ax.legend(frameon=False, fontsize=6)
    save(fig, "rq1_gain_by_turn_type")


def fig_gate_success_vs_compute(episodes: Optional[List[Dict[str, Any]]] = None,
                                gate: Optional[List[Dict[str, Any]]] = None) -> None:
    episodes = episodes if episodes is not None else _csv(RES / "episode_summary.csv")
    gate = gate if gate is not None else _csv(RES / "gate_summary.csv")
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    # Fixed depths as points
    for d in (1, 2, 3, 4):
        rows = [r for r in episodes if r.get("condition") == f"ouro_d{d}"
                and r.get("metric_family") != "nestful_official"]
        if not rows:
            continue
        # average across env/diff
        import statistics as stats
        xs = [_f(r["mean_C_compute"]) for r in rows if _f(r.get("mean_C_compute")) is not None]
        ys = [_f(r["success_rate"]) for r in rows if _f(r.get("success_rate")) is not None]
        if xs and ys:
            ax.scatter([stats.mean(xs)], [stats.mean(ys)], color=OURO[d], s=40, zorder=3, label=f"d={d}")
    # Gate thresholds
    by_tau: Dict[float, List[Tuple[float, float]]] = defaultdict(list)
    for r in gate:
        tau = _f(r.get("exit_threshold"))
        c = _f(r.get("mean_C_compute"))
        s = _f(r.get("success_rate"))
        if tau is not None and c is not None and s is not None:
            by_tau[tau].append((c, s))
    import statistics as stats
    for tau, pts in sorted(by_tau.items()):
        ax.scatter([stats.mean([p[0] for p in pts])], [stats.mean([p[1] for p in pts])],
                   marker="D", s=35, color=GATE.get(tau, "#333"), label=f"gate τ={tau:g}")
    ax.set_xlabel(r"$C_{\mathrm{compute}}$")
    ax.set_ylabel("success (mean over eval sets)")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=6)
    ax.set_title("Gate success vs compute")
    save(fig, "rq1_gate_success_vs_compute")


def fig_oracle_depth_hist(labels: Optional[List[Dict[str, Any]]] = None) -> None:
    if labels is None:
        p = RES / "oracle_labels_v1.jsonl"
        labels = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    types = ["planning", "dependency", "routine", "recovery"]
    depths = ["1", "2", "3", "4", "none"]
    fig, axes = plt.subplots(1, len(types), figsize=(9, 2.4), sharey=True)
    for ax, tt in zip(axes, types):
        sub = [str(l["oracle_depth"]) for l in labels if l.get("turn_type") == tt]
        c = Counter(sub)
        ax.bar(depths, [c.get(d, 0) for d in depths], color=OURO[4])
        ax.set_title(tt)
        ax.set_xlabel("oracle depth")
        if tt == types[0]:
            ax.set_ylabel("count")
    save(fig, "rq1_oracle_depth_hist")


def fig_gate_loops_by_turn_type(turns_path: Optional[Path] = None) -> None:
    """§6.1 — gate realized loops by turn type (if gate turns logged)."""
    path = turns_path or (ROOT / "outputs/rq1_depth_sweep/rq1_turns.jsonl")
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    if not path.exists():
        ax.set_title("gate loops (no data)")
        save(fig, "rq1_gate_loops_by_turn_type")
        return
    import statistics as stats
    by: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        if not str(t.get("condition", "")).startswith("ouro_gate_"):
            continue
        d = _f(t.get("depth_per_turn"))
        if d is not None:
            by[(t["condition"], t["turn_type"])].append(d)
    if not by:
        ax.set_title("gate loops (no gate turns in Eval B)")
        save(fig, "rq1_gate_loops_by_turn_type")
        return
    types = ["planning", "dependency", "routine", "recovery"]
    taus = sorted({k[0] for k in by})
    import numpy as np
    x = np.arange(len(types))
    w = 0.8 / max(len(taus), 1)
    for i, cond in enumerate(taus):
        ys = [stats.mean(by[(cond, tt)]) if by[(cond, tt)] else 0 for tt in types]
        ax.bar(x + i * w, ys, width=w, label=cond)
    ax.set_xticks(x + w * (len(taus) - 1) / 2)
    ax.set_xticklabels(types, rotation=20, ha="right")
    ax.set_ylabel("mean realized loops/token")
    ax.legend(frameon=False, fontsize=6)
    save(fig, "rq1_gate_loops_by_turn_type")


def main() -> None:
    fig_success_vs_depth()
    fig_format_validity()
    fig_turn_accuracy_by_type()
    fig_gain_by_turn_type()
    fig_gate_success_vs_compute()
    fig_oracle_depth_hist()
    fig_gate_loops_by_turn_type()
    print("figures →", FIG)


if __name__ == "__main__":
    main()
