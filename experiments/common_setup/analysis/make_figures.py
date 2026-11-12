#!/usr/bin/env python3
"""Generate every common-setup figure and table from logged results (master plan A.4/A.6).

    python experiments/common_setup/analysis/make_figures.py

Inputs (experiments/common_setup/results/): depth_verification.json, sft_{ouro,qwen}_train_log.jsonl,
g1/*.json, g1_latency/*.json, eval_splits.json, sft_data_manifest.json, deviations.yaml.
Outputs: report/figures/c0_*.{pdf,png} and report/tables/c0_*.tex.
"""

from __future__ import annotations

import glob
import importlib.metadata as md
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RES = HERE.parent / "results"
FIG = HERE.parent / "report" / "figures"
TAB = HERE.parent / "report" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# Appendix A.4 colours (colour follows the entity)
OURO = {1: "#86B6EF", 2: "#3987E5", 3: "#256ABF", 4: "#104281"}
QWEN = "#52514E"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "lines.linewidth": 1.6, "savefig.bbox": "tight", "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print("figure", name)


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def write_table(name, header, rows, align=None):
    align = align or "l" * len(header)
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(" & ".join(r) + r" \\") if r != "MIDRULE" else lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print("table", name)


def fmt(x, nd=3):
    if x is None:
        return "--"
    if isinstance(x, float):
        return f"{x:.{nd}g}" if abs(x) >= 1e4 or (0 < abs(x) < 1e-3) else f"{x:.{nd}f}".rstrip("0").rstrip(".") if nd else str(x)
    return str(x)


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


# ------------------------------------------------------------------ depth verification
def fig_depth():
    p = RES / "depth_verification.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    rows = d["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.4))
    ds = [r["depth"] for r in rows]
    ax = axes[0]
    ax.bar(ds, [r["layer_forward_calls"] for r in rows], color=[OURO[x] for x in ds], width=0.6)
    for x, r in zip(ds, rows):
        ax.text(x, r["layer_forward_calls"], str(r["layer_forward_calls"]), ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("Configured depth d (loops)")
    ax.set_ylabel(f"Decoder-layer forwards\n({d['generated_tokens']}-token generation)")
    ax.set_title("Layer forwards (24 × forwards × d)")
    ax.set_xticks(ds)
    ax = axes[1]
    ax.errorbar(ds, [1000 * r["latency_mean_s"] for r in rows], yerr=[1000 * r["latency_std_s"] for r in rows],
                color=OURO[4], marker="o", ms=4, capsize=2, label="Ouro-1.4B (d)")
    for x, r in zip(ds, rows):
        ax.plot([x], [1000 * r["latency_mean_s"]], "o", color=OURO[x], ms=5, zorder=3)
    ax.axhline(1000 * d["qwen"]["latency_mean_s"], color=QWEN, ls="--", lw=1.2, label="Qwen3-1.7B")
    ax.set_xlabel("Configured depth d (loops)")
    ax.set_ylabel("Latency per call (ms)")
    ax.set_title(f"Latency, 16 tok ({d['n_repeats']} reps, {d['gpu'].replace('NVIDIA ', '').replace(' 80GB PCIe', '')})")
    ax.set_xticks(ds)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "c0_depth_verification")


# ------------------------------------------------------------------ SFT loss
def _ema(xs, a=0.05):
    out, m = [], None
    for x in xs:
        m = x if m is None else (1 - a) * m + a * x
        out.append(m)
    return out


def fig_sft_loss():
    logs = {m: RES / f"sft_{m}_train_log.jsonl" for m in ("ouro", "qwen")}
    if not any(p.exists() for p in logs.values()):
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for m, p in logs.items():
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        st = [r["step"] for r in rows]
        lo = [r["loss"] for r in rows]
        c = OURO[4] if m == "ouro" else QWEN
        ls = "-" if m == "ouro" else "--"
        ax.plot(st, lo, color=c, alpha=0.18, lw=0.6)
        ax.plot(st, _ema(lo), color=c, ls=ls, label="Ouro-1.4B (d=4)" if m == "ouro" else "Qwen3-1.7B")
    ax.set_yscale("log")
    ax.set_xlabel("Optimizer step (16 examples)")
    ax.set_ylabel("Train loss (CE / action token)")
    ax.set_title("SFT loss (raw, faint; EMA 0.05, solid)")
    ax.legend(frameon=False)
    save(fig, "c0_sft_loss")


# ------------------------------------------------------------------ G1
def load_g1(sub="g1"):
    out = {}
    for f in glob.glob(str(RES / sub / "*.json")):
        s = json.loads(Path(f).read_text())
        out[(s["policy"], s["env"], s["depth"])] = s
    return out


def fig_sft_success(g1):
    if not g1:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=False)
    for ax, env, title in ((axes[0], "sokoban_easy", "Sokoban easy (val)"), (axes[1], "nestful_2", "NESTful 2-call (val, interactive)")):
        groups = [("Ouro\nd=1", "ouro", 1), ("Ouro\nd=2", "ouro", 2), ("Ouro\nd=3", "ouro", 3), ("Ouro\nd=4", "ouro", 4),
                  ("Qwen", "qwen", None)]
        w = 0.38
        for i, (lab, fam, d) in enumerate(groups):
            col = OURO[d] if fam == "ouro" else QWEN
            for j, stage in enumerate(("base", "sft")):
                s = g1.get((f"{fam}_{stage}", env, d))
                if not s:
                    continue
                x = i + (j - 0.5) * w
                y = s["success_rate"]
                lo, hi = s["success_ci95"]
                ax.bar(x, y, width=w * 0.92, color=col if stage == "sft" else "white", edgecolor=col, lw=1.0,
                       hatch=None if stage == "sft" else "////")
                ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], color="#333333", lw=0.8, capsize=1.5)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups])
        ax.set_ylabel("Success rate")
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.axhline(0.10, color="#999999", lw=0.7, ls=":")
    from matplotlib.patches import Patch

    axes[0].legend(handles=[Patch(facecolor="white", edgecolor="#555", hatch="////", label="before SFT (base)"),
                            Patch(facecolor="#555", label="after SFT")], frameon=False, loc="upper left")
    fig.text(0.5, -0.10, "Error bars: 95% bootstrap CI over val instances. Dotted line: G1 threshold (10%).",
             ha="center", fontsize=7)
    save(fig, "c0_sft_success")


def table_g1(g1, lat):
    rows = []
    order = [("ouro_base", d) for d in (1, 2, 3, 4)] + [("qwen_base", None)] + \
            [("ouro_sft", d) for d in (1, 2, 3, 4)] + [("qwen_sft", None)]
    for env, envlab in (("sokoban_easy", "Sokoban easy"), ("nestful_2", "NESTful 2-call")):
        for pol, d in order:
            s = g1.get((pol, env, d))
            if not s:
                continue
            l = lat.get((pol, env, d))
            rows.append([envlab, esc(pol), "--" if d is None else str(d), str(s["n_episodes"]),
                         f"{pct(s['success_rate'])} [{pct(s['success_ci95'][0])}, {pct(s['success_ci95'][1])}]",
                         pct(s["valid_format_rate"]), pct(s["per_turn_accuracy"]), f"{s['mean_tokens_gen']:.1f}",
                         f"{s['mean_flops'] / 1e12:.1f}", f"{l['mean_latency_s']:.2f}" if l else "--"])
        rows.append("MIDRULE")
    if rows and rows[-1] == "MIDRULE":
        rows.pop()
    write_table("c0_sft_results",
                ["Env", "Policy", "d", "n", r"Success \% [95\% CI]", r"Valid \%", r"Turn acc. \%", "Gen tok/ep",
                 "TFLOPs/ep", "Latency s/ep"], rows, "llrrlrrrrr")


# ------------------------------------------------------------------ tables
def table_versions():
    pk = ["torch", "transformers", "huggingface_hub", "peft", "numpy", "gym", "gym-sokoban", "lm-format-enforcer",
          "pydantic", "accelerate", "tokenizers"]
    rows = [[esc(p), esc(md.version(p))] for p in pk]
    rev = {}
    rf = Path("/backup/users/achowd10/models/base/REVISIONS.txt")
    try:
        from alc.paths import get_paths  # noqa: E402

        p = get_paths()
        rev = p.revisions
    except Exception:
        pass
    rows.append("MIDRULE")
    for k, v in rev.items():
        rows.append([esc(k), r"\texttt{" + v[:12] + "}"])
    for name in ("NESTFUL", "RAGEN"):
        c = (ROOT / "third_party" / f"{name}.COMMIT").read_text().strip()
        src = {"NESTFUL": "aaaallleen/NESTFUL", "RAGEN": "mll-lab-nu/RAGEN"}[name]
        rows.append([esc(src), r"\texttt{" + c[:12] + "}"])
    import platform

    rows.append([r"Python", platform.python_version()])
    write_table("c0_versions", ["Component", "Version / commit"], rows, "ll")
    del rf


def table_splits():
    s = json.loads((RES / "eval_splits.json").read_text())
    lv = yaml.safe_load((ROOT / "configs/common/eval_splits.yaml").read_text())["sokoban"]["levels"]
    rows = []
    for d, v in s["sokoban"].items():
        L = lv[d]
        rows.append(["Sokoban", d, f"{L['dim_room'][0]}x{L['dim_room'][1]}, {L['num_boxes']} box, sd {L['search_depth']}, {L['max_turns']} turns",
                     "0--99,999 (on the fly)", str(v["val"]["kept"]), str(v["test"]["kept"]),
                     f"{v['val']['optimal_len_mean']:.1f}"])
    n = s["nestful"]
    for b in ("2", "3", "4+"):
        rows.append(["NESTful", f"{b} calls", r"gold length + 3 turns", str(n["counts"]["train"][b]),
                     str(n["counts"]["val"][b]), str(n["counts"]["test"][b]), "--"])
    write_table("c0_eval_splits", ["Env", "Difficulty", "Setting", "Train", "Val", "Test", "Opt. len (val)"], rows,
                "lllrrrr")


def table_hparams():
    cfg = yaml.safe_load((ROOT / "configs/common/sft.yaml").read_text())
    man = json.loads((RES / "sft_data_manifest.json").read_text())
    tok = json.loads((RES / "sft_token_stats.json").read_text())
    rows = [["LoRA", f"r={cfg['lora_r']}, $\\alpha$={cfg['lora_alpha']}, dropout {cfg['lora_dropout']}"],
            ["Targets", esc(", ".join(cfg["lora_targets"]))],
            ["Optimizer", f"AdamW, lr {cfg['lr']:g}, cosine, warmup {cfg['warmup_ratio']:g}, wd {cfg['weight_decay']}, clip {cfg['grad_clip']}"],
            ["Batch", f"{cfg['batch_size']} examples/step, 1 epoch, max len {cfg['max_seq_len']}"],
            ["Precision", "bf16 weights, fp32 adapters, grad. checkpointing"],
            ["Ouro depth", f"d={cfg['depth']}, exit gate off (final-loop logits)"],
            ["Data: Sokoban", f"{man['sokoban']['examples']} turns, 1000 traj. (500/350/150), {sum(man['sokoban']['recovery_trajectories'].values())} with recovery"],
            ["Data: NESTful", f"{man['nestful']['examples']} turns, {man['nestful']['sequences']} train seqs, {man['nestful']['recovery_sequences']} with recovery"],
            ["Dropped (>4096 tok)", str(tok["dropped_over_max_seq_len_either_tokenizer"])],
            ["Loss", "CE on action tokens only"]]
    for m in ("ouro", "qwen"):
        cp = Path(f"/backup/users/achowd10/models/adapters/{m}_sft/ALC_CARD.json")
        if cp.exists():
            c = json.loads(cp.read_text())
            rows.append([f"{m}\\_sft run", f"{c['steps']} steps, {c['train_time_s'] / 3600:.2f} GPU-h ({esc(c['gpu'].replace('NVIDIA ', ''))}), final loss (last 50) {c['final_train_loss_mean_last50']:.4f}"])
    write_table("c0_sft_hparams", ["Setting", "Value"], rows, "lp{11cm}")


def table_deviations():
    p = RES / "deviations.yaml"
    if not p.exists():
        return
    rows = [[esc(d["planned"]), esc(d["done"]), esc(d["why"])] for d in yaml.safe_load(p.read_text())]
    write_table("c0_deviations", ["Planned", "Done", "Why"], rows, "p{4.2cm}p{4.6cm}p{6cm}")


def main():
    import sys

    sys.path.insert(0, str(ROOT))
    fig_depth()
    fig_sft_loss()
    g1 = load_g1("g1")
    lat = load_g1("g1_latency")
    fig_sft_success(g1)
    table_g1(g1, lat)
    table_versions()
    table_splits()
    table_hparams()
    table_deviations()


if __name__ == "__main__":
    main()
