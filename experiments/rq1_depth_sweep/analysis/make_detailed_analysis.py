#!/usr/bin/env python3
"""Detailed RQ1 analysis -> report_detailed/{figures,tables,numbers.json}.

Inputs
  outputs/rq1_depth_sweep/rq1_turns.jsonl        Eval B raw per-turn records (all conditions)
  results/rq1_state_annotations.jsonl            from annotate_states.py (solver optimal sets, gold chains)
  results/episode_summary.csv, results/eval_a_*.json, results/oracle_labels_v1.jsonl

Needs pandas + numpy + matplotlib (no GPU, no alc imports).

    python experiments/rq1_depth_sweep/analysis/make_detailed_analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = HERE.parents[2]
RES = EXP / "results"
OUT = EXP / "report_detailed"
FIG, TAB = OUT / "figures", OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
TURNS = ROOT / "outputs/rq1_depth_sweep/rq1_turns.jsonl"

B, SEED = 2000, 0
DEPTHS = [1, 2, 3, 4]
FIXED = [f"ouro_d{d}" for d in DEPTHS]
GATES = [0.3, 0.5, 0.7, 0.9]
TYPES = ["planning", "dependency", "routine", "recovery"]
ENVS = ["sokoban", "nestful"]
ENV_LABEL = {"sokoban": "Sokoban", "nestful": "NESTful (interactive)"}
DIFFS = {"sokoban": ["easy", "medium", "hard"], "nestful": ["2", "3", "4+"]}

# palette: depth = one-hue sequential ramp (Stage 0 style); turn types = fixed categorical order
OURO = {1: "#86B6EF", 2: "#3987E5", 3: "#256ABF", 4: "#104281"}
QWEN = "#52514E"
GATE = {0.3: "#f4a261", 0.5: "#e76f51", 0.7: "#c2410c", 0.9: "#7c2d12"}
TC = {"planning": "#257de0", "dependency": "#f47230", "routine": "#00b894", "recovery": "#c98a00"}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "lines.linewidth": 1.8, "lines.markersize": 5,
                     "savefig.bbox": "tight", "pdf.fonttype": 42, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": "#bdbdbd"})
NUM: dict = {}


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print("figure", name)


def pct(x, nd=1):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{nd}f}"


def write_tab(name, body):
    (TAB / f"{name}.tex").write_text(body)
    print("table", name)


# ----------------------------------------------------------------------------- load
def load():
    t = pd.read_json(TURNS, lines=True)
    t["key"] = t.instance_id + "|" + t.turn_idx.astype(str) + "|" + t.kind
    assert not t.duplicated(["condition", "key"]).any()
    ann = pd.read_json(RES / "rq1_state_annotations.jsonl", lines=True)
    return t, ann


def wide(t, cols=None):
    """State-level table: one row per Eval B state, correctness per condition."""
    cols = cols or FIXED + ["qwen"] + [f"ouro_gate_{g}" for g in GATES]
    meta = t[t.condition == "ouro_d4"][["key", "env", "difficulty", "instance_id", "turn_idx",
                                         "turn_type", "position", "kind", "state_hash"]]
    w = t.pivot(index="key", columns="condition", values="correct")[cols].astype(float)
    return meta.set_index("key").join(w).reset_index()


# --------------------------------------------------------------- cluster bootstrap
def boot(df, fn_cols, rng, B=B):
    """Paired instance-cluster bootstrap. fn_cols: dict name -> per-state value column.
    Returns {name: (point, lo, hi)} for the mean of each column."""
    inst = df.instance_id.astype("category").cat.codes.to_numpy()
    n_inst = inst.max() + 1
    cnt = np.bincount(inst, minlength=n_inst).astype(float)
    idx = rng.integers(0, n_inst, (B, n_inst))
    den = cnt[idx].sum(1)
    out = {}
    for name, col in fn_cols.items():
        s = np.bincount(inst, weights=df[col].to_numpy(float), minlength=n_inst)
        bs = s[idx].sum(1) / den
        out[name] = (float(df[col].mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)))
    return out


# ============================================================================ EVAL A
def eval_a():
    e = pd.read_csv(RES / "episode_summary.csv")
    e["difficulty"] = e.difficulty.astype(str)
    js = []
    for p in RES.glob("eval_a_*.json"):
        d = json.loads(p.read_text())
        if d.get("metric_family") == "nestful_official":
            continue
        js.append({"condition": d["condition"], "env": d["env"], "difficulty": str(d["difficulty"]),
                   "echo": d.get("echo_trap_rate"), "pta": d.get("per_turn_accuracy"),
                   **{f"pta_{k}": v["acc"] for k, v in (d.get("per_turn_accuracy_by_type") or {}).items()}})
    js = pd.DataFrame(js)
    ea = e[e.metric_family != "nestful_official"].merge(js, on=["condition", "env", "difficulty"], how="left")

    # --- figure: success vs depth (unconstrained solid, constrained dashed, Qwen ref)
    fig, axes = plt.subplots(1, 6, figsize=(10.5, 2.3), sharey=True)
    k = 0
    for env in ENVS:
        for diff in DIFFS[env]:
            ax = axes[k]; k += 1
            for constrained, ls, lab in [(False, "-", "Ouro (free)"), (True, "--", "Ouro (constrained)")]:
                sub = ea[(ea.env == env) & (ea.difficulty == diff) & ea.condition.isin(
                    [c + ("_constrained" if constrained else "") for c in FIXED])].sort_values("depth")
                ax.plot(sub.depth, sub.success_rate, ls, color=OURO[4] if not constrained else OURO[2],
                        marker="o", label=lab)
                if not constrained:
                    ax.fill_between(sub.depth, sub.success_ci95_lo, sub.success_ci95_hi, color=OURO[4], alpha=.12, lw=0)
            q = ea[(ea.env == env) & (ea.difficulty == diff) & (ea.condition == "qwen")].iloc[0]
            ax.axhline(q.success_rate, color=QWEN, ls=":", lw=1.4, label="Qwen3-1.7B (dense)")
            ax.set_title(f"{'Sokoban' if env == 'sokoban' else 'NESTful'} · {diff}")
            ax.set_xticks(DEPTHS); ax.set_xlabel("depth d"); ax.set_ylim(-0.02, 0.85)
    axes[0].set_ylabel("episode success")
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.1))
    save(fig, "d_success_vs_depth")

    # --- figure: success vs FLOPs (compute efficiency)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, env in zip(axes, ENVS):
        for diff, mk in zip(DIFFS[env], ["o", "s", "^"]):
            sub = ea[(ea.env == env) & (ea.difficulty == diff)]
            o = sub[sub.condition.isin(FIXED)].sort_values("depth")
            ax.plot(o.mean_flops / 1e12, o.success_rate, "-", marker=mk, color=OURO[3], label=f"Ouro d1→4 · {diff}")
            q = sub[sub.condition == "qwen"]
            ax.plot(q.mean_flops / 1e12, q.success_rate, mk, color=QWEN, ms=7, mfc="white", mew=1.5,
                    label=f"Qwen · {diff}")
        ax.set_xscale("log"); ax.set_xlabel("mean FLOPs per episode (TFLOP, log)")
        ax.set_title(ENV_LABEL[env])
    axes[0].set_ylabel("episode success")
    axes[0].legend(frameon=False, fontsize=6, ncol=2, loc="upper left")
    save(fig, "d_success_vs_flops")

    # --- table: Eval A main
    rows = []
    for env in ENVS:
        for diff in DIFFS[env]:
            cells = []
            for c in FIXED + ["qwen"]:
                r = ea[(ea.env == env) & (ea.difficulty == diff) & (ea.condition == c)].iloc[0]
                rc = ea[(ea.env == env) & (ea.difficulty == diff) & (ea.condition == c + "_constrained")]
                con = pct(rc.iloc[0].success_rate) if len(rc) else "--"
                cells.append(f"{pct(r.success_rate)} / {con}" if c != "qwen" else pct(r.success_rate))
            n = int(ea[(ea.env == env) & (ea.difficulty == diff)].n_episodes.iloc[0])
            rows.append(f"{'Sokoban' if env == 'sokoban' else 'NESTful'} & {diff} & {n} & " + " & ".join(cells) + r" \\")
    write_tab("d_eval_a_success", r"""\begin{tabular}{llr ccccc}
\toprule
Env & Diff. & $n$ & $d{=}1$ & $d{=}2$ & $d{=}3$ & $d{=}4$ & Qwen \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # --- table: format / turns / echo / compute at each depth (unconstrained)
    rows = []
    for env in ENVS:
        for c in FIXED + ["qwen"]:
            s = ea[(ea.env == env) & (ea.condition == c)]
            w = s.n_episodes
            avg = lambda col: float((s[col] * w).sum() / w.sum())  # noqa: E731
            rows.append(f"{'Sokoban' if env == 'sokoban' else 'NESTful'} & {c.replace('ouro_', 'Ouro ').replace('qwen', 'Qwen')} & "
                        f"{pct(avg('success_rate'))} & {pct(avg('valid_format_rate'))} & {avg('mean_turns'):.1f} & "
                        f"{avg('mean_tokens_gen'):.0f} & {pct(avg('echo'))} & {avg('mean_flops') / 1e12:.1f} & {avg('mean_latency_s'):.1f}" + r" \\")
        rows.append(r"\midrule")
    write_tab("d_eval_a_diagnostics", r"""\begin{tabular}{llrrrrrrr}
\toprule
Env & Condition & Succ.\,\% & Valid\,\% & Turns & Gen.\ tok & Echo\,\% & TFLOP & Lat.\,s \\
\midrule
""" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")

    # numbers
    for env in ENVS:
        s = ea[ea.env == env]
        for c in FIXED + ["qwen"] + [c + "_constrained" for c in FIXED]:
            x = s[s.condition == c]
            NUM[f"evalA_{env}_{c}_succ"] = float((x.success_rate * x.n_episodes).sum() / x.n_episodes.sum())
            NUM[f"evalA_{env}_{c}_valid"] = float((x.valid_format_rate * x.n_episodes).sum() / x.n_episodes.sum())
            NUM[f"evalA_{env}_{c}_echo"] = float((x.echo * x.n_episodes).sum() / x.n_episodes.sum()) if x.echo.notna().all() else None
            NUM[f"evalA_{env}_{c}_flops"] = float((x.mean_flops * x.n_episodes).sum() / x.n_episodes.sum())
    off = e[e.metric_family == "nestful_official"].set_index("condition").success_rate.to_dict()
    NUM["official"] = off
    return ea


# ============================================================================ EVAL B
def eval_b(t, ann, rng):
    w = wide(t)
    sok = ann[ann.env == "sokoban"][["state_hash", "opt", "mistake_action", "grid"]].drop_duplicates("state_hash")
    w = w.merge(sok, on="state_hash", how="left")
    w["chance"] = np.where(w.env == "sokoban", w.opt.str.len() / 4, 0.0)
    w["c_up"] = [float("Up" in o) if isinstance(o, list) else np.nan for o in w.opt]

    # --- accuracy table with cluster CIs
    rows, acc = [], {}
    for env in ENVS:
        for tt in TYPES:
            s = w[(w.env == env) & (w.turn_type == tt)]
            r = boot(s, {c: c for c in FIXED + ["qwen", "chance"]}, rng)
            acc[(env, tt)] = r
            cells = [f"{pct(r[c][0])} \\scriptsize{{[{pct(r[c][1], 0)},{pct(r[c][2], 0)}]}}" for c in FIXED + ["qwen"]]
            ch = pct(r["chance"][0]) if env == "sokoban" else "$\\approx$0"
            rows.append(f"{'Sokoban' if env == 'sokoban' else 'NESTful'} & {tt} & {len(s)} & {ch} & " + " & ".join(cells) + r" \\")
            for c in FIXED + ["qwen", "chance"]:
                NUM[f"acc_{env}_{tt}_{c}"] = r[c]
        s = w[w.env == env]
        r = boot(s, {c: c for c in FIXED + ["qwen", "chance"]}, rng)
        cells = [f"\\textbf{{{pct(r[c][0])}}}" for c in FIXED + ["qwen"]]
        rows.append(f" & \\textit{{all}} & {len(s)} & {pct(r['chance'][0]) if env == 'sokoban' else '$\\approx$0'} & " + " & ".join(cells) + r" \\ \midrule")
        for c in FIXED + ["qwen", "chance"]:
            NUM[f"acc_{env}_all_{c}"] = r[c]
    write_tab("d_turn_accuracy", r"""\begin{tabular}{llrr ccccc}
\toprule
Env & Turn type & $n$ & Chance & $d{=}1$ & $d{=}2$ & $d{=}3$ & $d{=}4$ & Qwen \\
\midrule
""" + "\n".join(rows)[:-len(r" \midrule")] + "\n\\bottomrule\n\\end{tabular}\n")

    # --- figure: accuracy vs depth by turn type
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
    for ax, env in zip(axes, ENVS):
        for tt in TYPES:
            r = acc[(env, tt)]
            y = [r[c][0] for c in FIXED]
            lo = [r[c][1] for c in FIXED]; hi = [r[c][2] for c in FIXED]
            ax.plot(DEPTHS, y, marker="o", color=TC[tt], label=tt)
            ax.fill_between(DEPTHS, lo, hi, color=TC[tt], alpha=.13, lw=0)
            ax.plot([4.6], [r["qwen"][0]], marker="D", color=TC[tt], mfc="white", mew=1.4, ms=5)
        if env == "sokoban":
            ch = float(w[w.env == env].chance.mean())
            ax.axhline(ch, color=INK2, ls=":", lw=1)
            ax.text(2.1, ch - 0.06, f"uniform-random chance ({100 * ch:.1f}%)", fontsize=6.5, color=INK2)
        ax.set_xlim(0.8, 4.85)
        ax.set_xticks(DEPTHS + [4.6]); ax.set_xticklabels(["1", "2", "3", "4", "Qwen"])
        ax.set_xlabel("depth d  (◇ = Qwen)"); ax.set_title(ENV_LABEL[env]); ax.set_ylim(0, 1)
    axes[0].set_ylabel("per-turn accuracy (strict)")
    axes[1].legend(frameon=False, loc="upper left")
    save(fig, "d_turn_accuracy_by_type")

    # --- gains with paired cluster CIs (d1->4, d2->4, d3->4) + chance-adjusted
    for a, b_ in [(1, 4), (2, 4), (3, 4)]:
        w[f"g{a}{b_}"] = w[f"ouro_d{b_}"] - w[f"ouro_d{a}"]
    w["g_ch4"] = w["ouro_d4"] - w["chance"]
    gains = {}
    for env in ENVS:
        for tt in TYPES + ["all"]:
            s = w[(w.env == env)] if tt == "all" else w[(w.env == env) & (w.turn_type == tt)]
            gains[(env, tt)] = boot(s, {"g14": "g14", "g24": "g24", "g34": "g34", "gch": "g_ch4"}, rng)
            for k_, v in gains[(env, tt)].items():
                NUM[f"gain_{env}_{tt}_{k_}"] = v

    fig, axes = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)
    for ax, (gk, title) in zip(axes, [("g14", "gain d=1→4"), ("g24", "gain d=2→4"), ("gch", "d=4 above chance")]):
        xs = np.arange(len(ENVS))
        for i, tt in enumerate(TYPES):
            for j, env in enumerate(ENVS):
                p, lo, hi = gains[(env, tt)][gk]
                x = j + (i - 1.5) * 0.19
                ax.bar(x, p, width=0.17, color=TC[tt], label=tt if j == 0 else None)
                ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], color=INK, lw=0.9, capsize=1.8)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(xs); ax.set_xticklabels(["Sokoban", "NESTful"]); ax.set_title(title)
    axes[0].set_ylabel("Δ per-turn accuracy (pp/100)")
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    save(fig, "d_gain_by_turn_type")

    rows = []
    for env in ENVS:
        for tt in TYPES + ["all"]:
            g = gains[(env, tt)]
            f = lambda k_: f"{100 * g[k_][0]:+.1f} \\scriptsize{{[{100 * g[k_][1]:+.0f},{100 * g[k_][2]:+.0f}]}}"  # noqa: E731
            rows.append(f"{'Sokoban' if env == 'sokoban' else 'NESTful'} & {tt if tt != 'all' else '\\textit{all}'} & {f('g14')} & {f('g24')} & {f('g34')} & "
                        + (f("gch") if env == "sokoban" else "--") + r" \\")
        rows.append(r"\midrule")
    write_tab("d_gains", r"""\begin{tabular}{ll cccc}
\toprule
Env & Turn type & $d1\!\to\!4$ & $d2\!\to\!4$ & $d3\!\to\!4$ & $d4-$chance \\
\midrule
""" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")

    # --- H1 concentration: share of net gain vs share of turns, and hard-minus-routine contrast
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for ax, env in zip(axes, ENVS):
        s = w[w.env == env]
        n_all = len(s)
        for gk, hatch_alpha, lab in [("g14", 1.0, "d1→4"), ("g24", 0.55, "d2→4")]:
            tot = s[gk].sum()
            for i, tt in enumerate(TYPES):
                st_ = s[s.turn_type == tt]
                share_turn, share_gain = len(st_) / n_all, st_[gk].sum() / tot
                NUM[f"conc_{env}_{tt}_{gk}"] = (share_turn, share_gain)
                x = i + (-0.2 if gk == "g14" else 0.2)
                ax.bar(x, share_gain / share_turn, width=0.38, color=TC[tt], alpha=hatch_alpha,
                       label=lab if i == 0 else None)
        ax.axhline(1, color=INK2, ls=":", lw=1)
        ax.set_xticks(range(4)); ax.set_xticklabels(TYPES, rotation=0)
        ax.set_title(ENV_LABEL[env])
    axes[0].set_ylabel("share of net gain ÷ share of turns")
    axes[1].text(1.6, 1.03, "= proportional", fontsize=6.5, color=INK2)
    h = [plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=a) for a in (1.0, .55)]
    axes[1].legend(h, ["d1→4 (solid)", "d2→4 (light)"], frameon=False, loc="upper right")
    save(fig, "d_h1_concentration")

    for env in ENVS:
        s = w[w.env == env].copy()
        s["hard"] = (s.turn_type != "routine").astype(float)
        for gk in (["g14", "g24", "gch"] if env == "sokoban" else ["g14", "g24"]):
            col = {"gch": "g_ch4"}.get(gk, gk)
            s["_h"] = np.where(s.hard == 1, s[col], np.nan)
            s["_r"] = np.where(s.hard == 0, s[col], np.nan)
            # contrast via bootstrap of group means
            inst = s.instance_id.astype("category").cat.codes.to_numpy(); n_inst = inst.max() + 1
            idx = rng.integers(0, n_inst, (B, n_inst))
            def gm(mask):
                v = np.bincount(inst, weights=np.where(mask, s[col], 0.0), minlength=n_inst)
                c = np.bincount(inst, weights=mask.astype(float), minlength=n_inst)
                return v[idx].sum(1) / c[idx].sum(1), v.sum() / c.sum()
            bh, ph = gm(s.hard.to_numpy() == 1); br, pr = gm(s.hard.to_numpy() == 0)
            d = bh - br
            NUM[f"h1contrast_{env}_{gk}"] = (float(ph - pr), float(np.quantile(d, .025)), float(np.quantile(d, .975)),
                                             float(ph), float(pr))
            rows.append((env, gk, ph, pr, ph - pr, np.quantile(d, .025), np.quantile(d, .975)))
    body = "\n".join(
        f"{'Sokoban' if e_ == 'sokoban' else 'NESTful'} & {({'g14': '$d1\\to4$', 'g24': '$d2\\to4$', 'gch': '$d4-$chance'})[g]} & "
        f"{100 * h:+.1f} & {100 * r:+.1f} & {100 * d:+.1f} \\scriptsize{{[{100 * lo:+.1f}, {100 * hi:+.1f}]}}" + r" \\"
        for e_, g, h, r, d, lo, hi in rows if not (e_ == "nestful" and rows.count((e_, g, h, r, d, lo, hi)) > 1))
    # dedupe nestful duplicate g24
    seen, lines = set(), []
    for ln in body.split("\n"):
        if ln not in seen:
            seen.add(ln); lines.append(ln)
    write_tab("d_h1_contrast", r"""\begin{tabular}{llccc}
\toprule
Env & Gain & Hard turns (P/D/R) & Routine & Hard $-$ routine [95\% CI] \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

    # --- gain by position and by difficulty
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.5))
    for ax, by, order in [(axes[0], "position", ["early", "middle", "late"]), (axes[1], "difficulty", None)]:
        lab = []
        xpos = 0
        for env in ENVS:
            levels = order or DIFFS[env]
            for lv in levels:
                s = w[(w.env == env) & (w[by].astype(str) == lv)]
                for i, tt in enumerate(TYPES):
                    st_ = s[s.turn_type == tt]
                    if len(st_) < 30:
                        continue
                    r = boot(st_, {"g": "g14"}, rng, B=500)["g"]
                    NUM[f"gain_{by}_{env}_{lv}_{tt}"] = r + (len(st_),)
                    x = xpos + (i - 1.5) * 0.2
                    ax.bar(x, r[0], width=0.18, color=TC[tt], label=tt if (xpos == 0) else None)
                    ax.errorbar(x, r[0], yerr=[[r[0] - r[1]], [r[2] - r[0]]], color=INK, lw=0.7, capsize=1.2)
                lab.append((xpos, f"{'Sok' if env == 'sokoban' else 'NES'}\n{lv}"))
                xpos += 1
            xpos += 0.5
        ax.set_xticks([p for p, _ in lab]); ax.set_xticklabels([l_ for _, l_ in lab], fontsize=6.5)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"gain d=1→4 by {by}")
    axes[0].set_ylabel("Δ accuracy")
    axes[0].legend(frameon=False, fontsize=6, ncol=2, loc="upper left")
    save(fig, "d_gain_by_position_difficulty")
    return w, acc, gains


# ===================================================================== Sokoban probes
def sokoban_probes(t, w, rng):
    sk = t[t.env == "sokoban"]
    # action distribution by depth
    dist = (sk[sk.condition.isin(FIXED + ["qwen"])].assign(action=lambda x: x.action.fillna("invalid"))
            .groupby("condition").action.value_counts(normalize=True).unstack().fillna(0))
    dist = dist.reindex(FIXED + ["qwen"])[["Up", "Down", "Left", "Right", "invalid"]] if "invalid" in dist else dist.reindex(FIXED + ["qwen"])
    NUM["sok_action_dist"] = dist.round(4).to_dict(orient="index")
    ent = {}
    for c in dist.index:
        p = dist.loc[c, ["Up", "Down", "Left", "Right"]].to_numpy(float); p = p[p > 0] / p.sum()
        ent[c] = float(-(p * np.log2(p)).sum())
    NUM["sok_action_entropy_bits"] = ent
    # optimal-action marginal (what a perfect policy would output)
    ref = w[w.env == "sokoban"]
    opt_marg = {a: float(np.mean([a in o for o in ref.opt])) for a in ["Up", "Down", "Left", "Right"]}
    NUM["sok_opt_marginal"] = opt_marg

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.5), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.55})
    ax = axes[0]
    cols = {"Up": "#257de0", "Down": "#f47230", "Left": "#00b894", "Right": "#c98a00", "invalid": "#bdbdbd"}
    labels = ["d=1", "d=2", "d=3", "d=4", "Qwen"]
    blab = [f"{l_}  (H={ent[c]:.2f} b)" for l_, c in zip(labels, dist.index)]
    left = np.zeros(len(dist))
    for a in dist.columns:
        ax.barh(blab, dist[a], left=left, color=cols[a], label=a, edgecolor="white", linewidth=1)
        for i, v in enumerate(dist[a]):
            if v > .09:
                ax.text(left[i] + v / 2, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.5, color="white")
        left += dist[a].to_numpy()
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.grid(False)
    ax.set_title("Sokoban: share of emitted actions (all Eval B states)")
    ax.legend(ncol=5, frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.1))

    # recovery: accuracy by direction of the injected mistake (reverse is optimal 97% of time)
    ax = axes[1]
    rec = w[(w.env == "sokoban") & (w.turn_type == "recovery")]
    rev = {"Up": "Down", "Down": "Up", "Left": "Right", "Right": "Left"}
    rec = rec.assign(rev_opt=[rev.get(m) in o if isinstance(o, list) else False for m, o in zip(rec.mistake_action, rec.opt)])
    NUM["sok_rec_reverse_optimal"] = float(rec.rev_opt.mean())
    mat = rec.groupby("mistake_action")[FIXED + ["qwen"]].mean().reindex(["Down", "Up", "Left", "Right"])
    NUM["sok_rec_by_mistake"] = mat.round(4).to_dict(orient="index")
    im = ax.imshow(mat.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels(labels)
    ax.set_yticks(range(4)); ax.set_yticklabels([f"{m} (fix: {rev[m]})" for m in mat.index])
    for i in range(4):
        for j in range(5):
            v = mat.to_numpy()[i, j]
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.5, color="white" if v > .55 else INK)
    ax.grid(False); ax.set_title("Sokoban recovery accuracy (%) by injected mistake")
    save(fig, "d_sokoban_latching")

    # how often models play the reverse / repeat the mistake on recovery turns
    r2 = t[(t.env == "sokoban") & (t.turn_type == "recovery") & t.condition.isin(FIXED + ["qwen"])].merge(
        w[["key", "mistake_action"]], on="key")
    r2["plays_rev"] = r2.action == r2.mistake_action.map(rev)
    r2["plays_same"] = r2.action == r2.mistake_action
    NUM["sok_rec_behaviour"] = r2.groupby("condition")[["plays_rev", "plays_same", "correct"]].mean().round(4).to_dict(orient="index")

    # constant-policy baselines
    NUM["sok_const_policy"] = {a: float(np.mean([a in o for o in ref.opt])) for a in ["Up", "Down", "Left", "Right"]}
    NUM["sok_const_up_by_type"] = ref.groupby("turn_type").c_up.mean().to_dict()


# ===================================================================== NESTful taxonomy
ERR_ORDER = ["correct", "wrong args", "wrong fn: skips ahead", "wrong fn: other gold fn", "wrong fn: off-chain",
             "premature final", "extra call (should answer)", "malformed / schema echo", "invalid format", "other"]
ERR_COL = {"correct": "#008a17", "wrong args": "#f2a600", "wrong fn: skips ahead": "#f47230",
           "wrong fn: other gold fn": "#ec4647", "wrong fn: off-chain": "#9b2226", "premature final": "#6a4ce2",
           "extra call (should answer)": "#ee7fac", "malformed / schema echo": "#52514E",
           "invalid format": "#bdbdbd", "other": "#e6e6e6"}


def nestful_taxonomy(t, ann):
    n = t[(t.env == "nestful") & t.condition.isin(FIXED + ["qwen"])].merge(
        ann[ann.env == "nestful"][["state_hash", "gold_chain", "matched", "expected", "mistake"]].drop_duplicates("state_hash"),
        on="state_hash", how="left")

    def parse(a):
        try:
            return json.loads(a) if isinstance(a, str) else a
        except Exception:
            return None
    n["act"] = n.action.apply(parse)

    def cat(r):
        a, e = r.act, r.expected
        if r.correct:
            return "correct"
        if not r.valid_format or not isinstance(a, dict) or "raw" in a:
            return "invalid format"
        if "final_answer" in a:
            return "other" if "final_answer" in e else "premature final"
        if "name" not in a or "arguments" not in a:
            return "malformed / schema echo"
        if "final_answer" in e:
            return "extra call (should answer)"
        if a.get("name") != e.get("name"):
            ch, m = r.gold_chain or [], int(r.matched)
            if m + 1 < len(ch) and a["name"] in ch[m + 1:]:
                return "wrong fn: skips ahead"
            if a["name"] in ch:
                return "wrong fn: other gold fn"
            return "wrong fn: off-chain"
        return "wrong args"
    n["err"] = n.apply(cat, axis=1)
    ct = pd.crosstab([n.turn_type, n.condition], n.err, normalize="index")
    for c in ERR_ORDER:
        if c not in ct:
            ct[c] = 0.0
    ct = ct[ERR_ORDER]
    NUM["nest_err"] = {f"{a}|{b}": v for (a, b), v in ct.round(4).to_dict(orient="index").items()}
    allc = pd.crosstab(n.condition, n.err, normalize="index").reindex(columns=ERR_ORDER, fill_value=0).reindex(FIXED + ["qwen"])
    NUM["nest_err_all"] = allc.round(4).to_dict(orient="index")

    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.6), sharey=True)
    labels = ["d=1", "d=2", "d=3", "d=4", "Qwen"]
    for ax, tt in zip(axes, TYPES):
        sub = ct.loc[tt].reindex(FIXED + ["qwen"])
        bottom = np.zeros(5)
        for c in ERR_ORDER:
            v = sub[c].to_numpy()
            if v.sum() == 0:
                continue
            ax.bar(labels, v, bottom=bottom, color=ERR_COL[c], label=c, edgecolor="white", linewidth=0.8, width=0.75)
            bottom += v
        ax.set_title(f"NESTful · {tt}"); ax.grid(False); ax.set_ylim(0, 1)
    axes[0].set_ylabel("share of turns")
    h, l_ = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        hh, ll = ax.get_legend_handles_labels()
        for a_, b_ in zip(hh, ll):
            if b_ not in l_:
                h.append(a_); l_.append(b_)
    order = [l_.index(c) for c in ERR_ORDER if c in l_]
    fig.legend([h[i] for i in order], [l_[i] for i in order], ncol=5, frameon=False, fontsize=6.5,
               loc="lower center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "d_nestful_error_taxonomy")

    rows = []
    for c in ERR_ORDER:
        if allc[c].sum() == 0:
            continue
        rows.append(f"{c} & " + " & ".join(pct(allc.loc[k, c]) for k in FIXED + ["qwen"]) + r" \\")
    write_tab("d_nestful_errors", r"""\begin{tabular}{l ccccc}
\toprule
Outcome (all NESTful Eval B turns) & $d{=}1$ & $d{=}2$ & $d{=}3$ & $d{=}4$ & Qwen \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return n


# ===================================================================== oracle & churn
def oracle_churn(w):
    M = w[FIXED].to_numpy().astype(bool)
    any_ok = M.any(1)
    first = np.where(any_ok, M.argmax(1) + 1, 0)
    # stable depth: smallest d with correct at all d' >= d (requires correct at 4)
    stable = np.zeros(len(w), int)
    for d in [4, 3, 2, 1]:
        ok = M[:, d - 1:].all(1)
        stable = np.where(ok, d, stable)
    w = w.assign(oracle=first, stable=stable, nonmono=[any(r[i] and not r[j] for i in range(4) for j in range(i + 1, 4)) for r in M])
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6), sharey=True)
    for ax, env in zip(axes, ENVS):
        s = w[w.env == env]
        labs = []
        for i, tt in enumerate(TYPES):
            st_ = s[s.turn_type == tt]
            h = np.array([(st_.oracle == d).mean() for d in [1, 2, 3, 4, 0]])
            hs = np.array([(st_.stable == d).mean() for d in [1, 2, 3, 4]])
            NUM[f"oracle_{env}_{tt}"] = dict(zip(["d1", "d2", "d3", "d4", "none"], h.round(4).tolist()))
            NUM[f"stable_{env}_{tt}"] = dict(zip(["d1", "d2", "d3", "d4"], hs.round(4).tolist()))
            NUM[f"nonmono_{env}_{tt}"] = float(st_.nonmono.mean())
            NUM[f"needgt1_{env}_{tt}"] = float(((st_.oracle > 1)).mean() / max(1e-9, (st_.oracle > 0).mean()))
            bottom = 0
            for d, v, c in zip([1, 2, 3, 4, 0], h, [OURO[1], OURO[2], OURO[3], OURO[4], "#d9d9d9"]):
                ax.bar(i, v, bottom=bottom, color=c, width=0.7, edgecolor="white", linewidth=0.8,
                       label=(f"oracle d={d}" if d else "no depth correct") if i == 0 else None)
                if v > .07:
                    ax.text(i, bottom + v / 2, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if d in (2, 3, 4) else INK)
                bottom += v
            rows.append(f"{'Sokoban' if env == 'sokoban' else 'NESTful'} & {tt} & {len(st_)} & " +
                        " & ".join(pct(x) for x in h) + f" & {pct(hs[3] + hs[2] + hs[1] + hs[0])} & {pct(st_.nonmono.mean())}" + r" \\")
        ax.set_xticks(range(4)); ax.set_xticklabels(TYPES); ax.set_title(ENV_LABEL[env]); ax.grid(False)
        s_all = s
        h = np.array([(s_all.oracle == d).mean() for d in [1, 2, 3, 4, 0]])
        NUM[f"oracle_{env}_all"] = dict(zip(["d1", "d2", "d3", "d4", "none"], h.round(4).tolist()))
        NUM[f"nonmono_{env}_all"] = float(s_all.nonmono.mean())
        rows.append(r"\midrule")
    axes[0].set_ylabel("share of states")
    axes[1].legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "d_oracle_depth")
    write_tab("d_oracle", r"""\begin{tabular}{llr ccccc cc}
\toprule
Env & Type & $n$ & $d^*{=}1$ & $d^*{=}2$ & $d^*{=}3$ & $d^*{=}4$ & none & Stable\,@\,$\le4$ & Non-mono. \\
\midrule
""" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")
    NUM["oracle_all"] = {str(d): float((w.oracle == d).mean()) for d in [0, 1, 2, 3, 4]}
    NUM["nonmono_all"] = float(w.nonmono.mean())

    # churn between consecutive depths
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.5), sharey=True)
    for ax, env in zip(axes, ENVS):
        s = w[w.env == env]
        for i, tt in enumerate(TYPES):
            st_ = s[s.turn_type == tt]
            for j, (a, b_) in enumerate([(1, 2), (2, 3), (3, 4)]):
                A, Bv = st_[f"ouro_d{a}"].to_numpy(bool), st_[f"ouro_d{b_}"].to_numpy(bool)
                gain, loss = float((~A & Bv).mean()), float((A & ~Bv).mean())
                NUM[f"churn_{env}_{tt}_{a}{b_}"] = (gain, loss)
                x = i + (j - 1) * 0.27
                ax.bar(x, gain, width=0.25, color=OURO[b_], edgecolor="white")
                ax.bar(x, -loss, width=0.25, color=OURO[b_], alpha=0.45, edgecolor="white", hatch="///")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(4)); ax.set_xticklabels(TYPES); ax.set_title(ENV_LABEL[env])
    axes[0].set_ylabel("share of states: fixed (+) / broken (−)")
    h = [plt.Rectangle((0, 0), 1, 1, color=OURO[b_]) for b_ in (2, 3, 4)]
    axes[1].legend(h, ["d1→2", "d2→3", "d3→4"], frameon=False, fontsize=6.5, loc="upper right")
    save(fig, "d_churn")
    return w


# ===================================================================== gate
def gate(t, w, rng):
    g = t[t.condition.str.startswith("ouro_gate")].copy()
    g["tau"] = g.condition.str.replace("ouro_gate_", "").astype(float)
    g = g.merge(w[["key", "oracle", "stable"]], on="key", how="left")
    res = g.groupby(["env", "tau"]).agg(acc=("correct", "mean"), loops=("depth_per_turn", "mean")).reset_index()
    NUM["gate_evalB"] = {f"{r.env}|{r.tau}": (r.acc, r.loops) for r in res.itertuples()}
    by_type = g.groupby(["env", "tau", "turn_type"]).agg(acc=("correct", "mean"), loops=("depth_per_turn", "mean")).reset_index()
    NUM["gate_by_type"] = {f"{r.env}|{r.tau}|{r.turn_type}": (r.acc, r.loops) for r in by_type.itertuples()}
    # does the gate spend loops where they are needed? loops vs oracle depth
    corr = {}
    for env in ENVS:
        for tau in [0.3, 0.5, 0.7]:
            s = g[(g.env == env) & (g.tau == tau) & (g.oracle > 0)]
            rk = lambda x: x.rank().to_numpy()  # noqa: E731
            corr[f"{env}|{tau}"] = float(np.corrcoef(rk(s.depth_per_turn), rk(s.oracle))[0, 1])
            NUM[f"gate_loops_by_oracle_{env}_{tau}"] = g[(g.env == env) & (g.tau == tau)].groupby("oracle").depth_per_turn.mean().round(3).to_dict()
    NUM["gate_spearman_loops_oracle"] = corr

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.6))
    for ax, env in zip(axes[:2], ENVS):
        fx = [(d / 4, NUM[f"acc_{env}_all_ouro_d{d}"][0]) for d in DEPTHS]
        ax.plot([x for x, _ in fx], [y for _, y in fx], "-o", color=OURO[3], label="fixed d=1..4")
        for d, (x, y) in zip(DEPTHS, fx):
            ax.annotate(f"d={d}", (x, y), xytext=(4, -9), textcoords="offset points", fontsize=6.5, color=INK2)
        for tau in GATES:
            r = res[(res.env == env) & (res.tau == tau)].iloc[0]
            ax.plot(r.loops / 4, r.acc, "o", color=GATE[tau], ms=7, label=f"gate τ={tau}")
        ax.set_xlabel("realized C_compute (loops/4)"); ax.set_title(f"{ENV_LABEL[env]} · Eval B")
        ax.set_xlim(0.2, 1.05)
    axes[0].set_ylabel("per-turn accuracy"); axes[0].legend(frameon=False, fontsize=6.3, loc="lower right")
    ax = axes[2]
    for i, env in enumerate(ENVS):
        for k, tt in enumerate(TYPES):
            r = by_type[(by_type.env == env) & (by_type.tau == 0.3) & (by_type.turn_type == tt)].iloc[0]
            ax.bar(i + (k - 1.5) * 0.19, r.loops, width=0.17, color=TC[tt], label=tt if i == 0 else None)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Sokoban", "NESTful"]); ax.set_ylim(1, 4)
    ax.set_ylabel("mean realized loops / token"); ax.set_title("gate τ=0.3: loops by turn type")
    ax.legend(frameon=False, fontsize=6.3, ncol=2, loc="upper left")
    save(fig, "d_gate")

    # table: Eval A gate
    e = pd.read_csv(RES / "gate_summary.csv")
    rows = []
    for env in ENVS:
        for tau in GATES:
            s = e[(e.env == env) & (e.exit_threshold == tau)]
            ww = s.n_episodes
            rb = res[(res.env == env) & (res.tau == tau)].iloc[0]
            rows.append(f"{'Sokoban' if env == 'sokoban' else 'NESTful'} & {tau} & {pct((s.success_rate * ww).sum() / ww.sum())} & "
                        f"{(s.mean_C_compute * ww).sum() / ww.sum():.3f} & {pct(rb.acc)} & {rb.loops:.2f}" + r" \\")
        d4 = NUM[f"evalA_{env}_ouro_d4_succ"]
        rows.append(f" & fixed $d{{=}}4$ & {pct(d4)} & 1.000 & {pct(NUM[f'acc_{env}_all_ouro_d4'][0])} & 4.00" + r" \\ \midrule")
    write_tab("d_gate", r"""\begin{tabular}{ll cc cc}
\toprule
 & & \multicolumn{2}{c}{Eval A (episodes)} & \multicolumn{2}{c}{Eval B (per turn)} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Env & $\tau$ & Succ.\,\% & $C_{\text{compute}}$ & Acc.\,\% & loops/token \\
\midrule
""" + "\n".join(rows)[:-len(r" \midrule")] + "\n\\bottomrule\n\\end{tabular}\n")


# ===================================================================== qualitative
def qualitative(t, w, n):
    ex = {}
    sk = w[w.env == "sokoban"]
    raw = t.pivot(index="key", columns="condition", values="raw_text")
    act = t.pivot(index="key", columns="condition", values="action")

    def sok_case(mask, label, k=1):
        s = sk[mask].sort_values("key").head(k)
        out = []
        for r in s.itertuples():
            out.append({"label": label, "id": r.instance_id, "turn": int(r.turn_idx), "type": r.turn_type,
                        "grid": r.grid, "opt": r.opt, "mistake": r.mistake_action,
                        "actions": {c: (act.loc[r.key, c] if isinstance(act.loc[r.key, c], str) else
                                        "INVALID: " + str(raw.loc[r.key, c])[:40]) for c in FIXED + ["qwen"]}})
        return out
    M = sk[FIXED].to_numpy(bool)
    ex["sok_monotone_push"] = sok_case((sk.turn_type == "dependency") & (~M[:, 0]) & (~M[:, 1]) & M[:, 2] & M[:, 3] & (sk.difficulty == "easy"), "dependency, solved from d=3")
    ex["sok_routine_regress"] = sok_case((sk.turn_type == "routine") & M[:, 2] & ~M[:, 3] & (sk.difficulty == "easy"), "routine, right at d=3 wrong at d=4")
    ex["sok_recovery_fail"] = sok_case((sk.turn_type == "recovery") & ~M.any(1) & (sk.difficulty == "easy"), "recovery, no depth correct")
    ex["sok_planning_invalid_d1"] = sok_case((sk.turn_type == "planning") & (sk.difficulty == "easy") & M[:, 3] & ~M[:, 0], "planning, d=1 off-format", 1)

    def nes_case(mask, label):
        s = n[mask].sort_values("key").head(1)
        out = []
        for r in s.itertuples():
            rr = n[n.key == r.key].set_index("condition")
            out.append({"label": label, "id": r.instance_id, "turn": int(r.turn_idx), "type": r.turn_type,
                        "expected": r.expected, "mistake": r.mistake,
                        "outputs": {c: str(rr.loc[c, "raw_text"])[:230] for c in FIXED + ["qwen"]},
                        "err": {c: rr.loc[c, "err"] for c in FIXED + ["qwen"]}})
        return out
    d1 = n.condition == "ouro_d1"
    ex["nes_schema_echo"] = nes_case(d1 & (n.err == "malformed / schema echo") & (n.turn_type == "planning"), "d=1 echoes a tool schema")
    keys_extra = set(n[d1 & (n.err == "extra call (should answer)")].key) & set(n[(n.condition == "ouro_d4") & n.correct].key)
    ex["nes_extra_call"] = nes_case(n.key.isin(keys_extra) & d1, "d=1 keeps calling; d=4 answers")
    keys_skip = set(n[(n.condition == "ouro_d4") & (n.err == "wrong fn: skips ahead") & (n.turn_type == "recovery")].key)
    ex["nes_recovery_skip"] = nes_case(n.key.isin(keys_skip) & (n.condition == "ouro_d4"), "recovery: d=4 ignores the bad result")
    keys_rec_ok = set(n[(n.condition == "ouro_d4") & n.correct & (n.turn_type == "recovery")].key) - set(n[(n.condition == "ouro_d2") & n.correct].key)
    ex["nes_recovery_fixed"] = nes_case(n.key.isin(keys_rec_ok) & (n.condition == "ouro_d4"), "recovery: fixed only at d>=3")
    (OUT / "qualitative_examples.json").write_text(json.dumps(ex, indent=1, default=str))
    print("qualitative examples written")


def main():
    rng = np.random.default_rng(SEED)
    t, ann = load()
    NUM["n_states"] = int(t[t.condition == "ouro_d4"].shape[0])
    eval_a()
    w, acc, gains = eval_b(t, ann, rng)
    sokoban_probes(t, w, rng)
    n = nestful_taxonomy(t, ann)
    w = oracle_churn(w)
    gate(t, w, rng)
    qualitative(t, w, n)
    (OUT / "numbers.json").write_text(json.dumps(NUM, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item()))
    print("numbers ->", OUT / "numbers.json")


if __name__ == "__main__":
    main()
