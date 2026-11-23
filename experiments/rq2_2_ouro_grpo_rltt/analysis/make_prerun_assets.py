#!/usr/bin/env python3
"""Tables, figures and number macros of the pre-run report, generated from logged files only.

    python experiments/rq2_2_ouro_grpo_rltt/scripts/estimate_eta.py     # first
    python experiments/rq2_2_ouro_grpo_rltt/analysis/make_prerun_assets.py

Reads the smoke logs, ``results/batched_generation_check*.json`` and ``results/eta_estimate.json``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
sys.path.insert(0, str(ROOT))
from alc.paths import get_paths  # noqa: E402

RES = STUDY / "results"
OUT = STUDY / "report" / "prerun"
TAB, FIG = OUT / "tables", OUT / "figures"
SMOKE = get_paths().outputs / "rq2_2_ouro_grpo_rltt"
BUDGETS = (25, 50, 100, 200)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
ESC = {"_": r"\_", "%": r"\%", "&": r"\&"}


def jl(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def esc(s):
    return "".join(ESC.get(c, c) for c in str(s))


def tab(name, header, rows, align=None):
    TAB.mkdir(parents=True, exist_ok=True)
    a = align or "l" + "r" * (len(header) - 1)
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    (TAB / f"{name}.tex").write_text(
        "\\begin{tabular}{" + a + "}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n" + body
        + "\n\\bottomrule\n\\end{tabular}\n")


def run(name):
    d = SMOKE / name
    val = jl(d / "val_log.jsonl") if (d / "val_log.jsonl").exists() else []
    return jl(d / "train_log.jsonl")[0], val


def groups(name):
    """group id -> its episodes, in rollout order."""
    out = {}
    for r in jl(SMOKE / name / "rollouts.jsonl"):
        out.setdefault(r["group_id"], []).append(r)
    return out


def budgets(e, env):
    """{steps: (low hours, high hours)} for one run, scaling the curriculum proportionally."""
    out = {}
    base = 200
    for s in BUDGETS:
        n_val = s // 25 + 1
        val_h = n_val * e["val_s_each"] / 3600
        out[s] = (e["train_h_low"] * s / base + val_h, e["train_h_high"] * s / base + val_h)
    return out


def main():
    eta = json.loads((RES / "eta_estimate.json").read_text())
    bf16 = json.loads((RES / "batched_generation_check.json").read_text())
    fp32 = json.loads((RES / "batched_generation_check_fp32_same_states.json").read_text())
    g = {e: run(f"rq22_ouro_grpo_{e}_curriculum_s0_smoke") for e in ("sokoban", "nestful")}
    r_exit = run("rq22_ouro_rltt_sokoban_curriculum_s0_smoke")
    r_lin = run("rq22_ouro_rlttlinw_sokoban_curriculum_s0_smoke")
    r_nes = run("rq22_ouro_rltt_nestful_curriculum_s0_smoke")
    fg, fr = run("rq22_ouro_grpo_sokoban_s0_fullstep"), run("rq22_ouro_rltt_sokoban_s0_fullstep")
    N = {}

    # --- smoke runs ---------------------------------------------------------------
    rows = []
    for lab, (tr, _val) in (("GRPO Sokoban", fg), ("RLTT exit-PDF Sokoban", fr), ("GRPO Sokoban", g["sokoban"]),
                            ("RLTT exit-PDF Sokoban", r_exit), ("RLTT linear Sokoban", r_lin),
                            ("GRPO NESTful", g["nestful"]), ("RLTT exit-PDF NESTful", r_nes)):
        rows.append([esc(lab), f"{tr['train/episodes']:.0f}", f"{tr['rollout_s']:.0f}", f"{tr['update_s'] - tr.get('update/probe_s', 0):.0f}",
                     f"{tr['update/probe_s']:.0f}" if "update/probe_s" in tr else "---", f"{tr['step_s']:.0f}",
                     f"{tr['gpu_mem_peak_gb']:.1f}", f"{tr['update/grad_norm']:.2f}", f"{tr['update/entropy']:.3f}",
                     f"{tr['grpo/zero_var_groups']:.0f} of {tr['grpo/n_groups']:.0f}"])
    tab("smoke", ["Run (1 step)", "Episodes", "Rollout (s)", "Update (s)", "Probe (s)", "Step (s)", "Peak (GB)", "Grad norm",
                  "Entropy", "Groups dropped"], rows, "lrrrrrrrrr")

    # --- per-loop gradient ----------------------------------------------------------
    def grad(tr):  # weights of the probed tokens; constant weights (linear) are the same for every token
        return {k: (tr.get(f"update/weight_probe_loop{k}", tr[f"update/weight_loop{k}"]), tr[f"update/gradfrac_loop{k}"],
                    tr[f"update/gradcos_loop{k}"], tr[f"update/gradnorm_loop{k}"]) for k in range(1, 5)}
    panels = (("Sokoban, exit-PDF\n(full step)", fr[0]), ("NESTful, exit-PDF\n(smoke)", r_nes[0]),
              ("Sokoban, linear\n(smoke)", r_lin[0]))
    ge, gn, gl = (grad(tr) for _, tr in panels)
    tab("grad_share", ["Loop", "Weight", "Grad share", "Cosine", "Weight", "Grad share", "Cosine", "Weight", "Grad share", "Cosine"],
        [[str(k)] + [x for gg in (ge, gn, gl) for x in (f"{gg[k][0]:.2f}", f"{100 * gg[k][1]:.1f}\\%", f"{gg[k][2]:.2f}")]
         for k in range(1, 5)])
    f = TAB / "grad_share.tex"
    f.write_text(f.read_text().replace("\\toprule\n", "\\toprule\n & \\multicolumn{3}{c}{Sokoban, exit-PDF} & "
                 "\\multicolumn{3}{c}{NESTful, exit-PDF} & \\multicolumn{3}{c}{Sokoban, linear} \\\\\n", 1))
    N["probeTokSok"], N["probeTokNes"], N["probeTokLin"] = (f"{tr['update/probe_tokens']:.0f}" for _, tr in panels)
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5), sharey=True)
    for ax, (title, tr), gg in zip(axes, panels, (ge, gn, gl)):
        x = range(1, 5)
        ax.bar([i - 0.2 for i in x], [gg[k][0] for k in x], width=0.36, color="#B8B7B2", label="loss weight")
        ax.bar([i + 0.2 for i in x], [gg[k][1] for k in x], width=0.36, color="#1BAF7A", label="share of gradient")
        for k in x:
            ax.text(k - 0.2, gg[k][0] + 0.02, f"{100 * gg[k][0]:.0f}", ha="center", fontsize=6)
            ax.text(k + 0.22, gg[k][1] + 0.02, f"{100 * gg[k][1]:.0f}" if gg[k][1] >= 0.01 else f"{100 * gg[k][1]:.1f}",
                    ha="center", fontsize=6)
        ax.set_xticks(list(x))
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
        ax.set_xlabel("Loop")
        ax.set_title(f"{title}\n{tr['update/probe_tokens']:.0f} tokens", fontsize=7.5)
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / "grad_share.pdf", bbox_inches="tight")
    fig.savefig(FIG / "grad_share.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- batching check -------------------------------------------------------------
    rows = []
    f32 = {r["env"]: r for r in fp32["results"]}
    for r in bf16["results"]:
        e = r["env"]
        rows.append([e, f"{r['states']}", f"{r['exact_match']}/{r['states']}",
                     f"{f32[e]['exact_match']}/{f32[e]['states']}", f"{r['time_sequential_s']:.1f}", f"{r['time_batched_s']:.1f}",
                     f"{r['speedup']:.1f}$\\times$", f"{r['gpu_mem_peak_batched_gb']:.1f}"])
    tab("batching", ["Env", "States", "bf16 match", "fp32 match, same states", "Seq. (s)", "Batched (s)", "Speedup", "Peak (GB)"], rows)
    rows = []
    for r in bf16["results"]:
        for m in r["mismatches"]:
            if m["kind"] != "batched_vs_seq":
                continue
            rows.append([r["env"], esc(m["difficulty"]), f"{m['margin_at_first_diff']:.3f}", str(m["first_diff_token"]),
                         "\\texttt{" + esc(m["seq_text"])[:34].replace("{", "\\{").replace("}", "\\}").replace("$", "\\$") + "}",
                         "\\texttt{" + esc(m["batched_text"])[:34].replace("{", "\\{").replace("}", "\\}").replace("$", "\\$") + "}"])
    tab("mismatches", ["Env", "Difficulty", "Logit margin", "Token", "Sequential (truncated)", "Batched (truncated)"], rows, "llrrll")

    # --- training groups of the full step ----------------------------------------------
    grp = groups("rq22_ouro_rltt_sokoban_s0_fullstep")
    kept = {k: v for k, v in grp.items() if v[0]["kept"]}
    allwin = [k for k, v in kept.items() if all(e["success"] for e in v)]
    allfail = [k for k, v in grp.items() if not any(e["success"] for e in v)]
    N.update(nGroups=str(len(grp)), nKept=str(len(kept)), nAllWin=str(len(allwin)), nAllFail=str(len(allfail)),
             nMixed=str(len(kept) - len(allwin)))
    rows = []
    for gid, lab in (("0-0", "mixed"), ("0-13", "all solved, one took 1 extra move"), ("0-4", "all failed")):
        v = grp[gid]
        rows.append([lab, ", ".join(f"{e['reward']:.2f}" for e in v),
                     ", ".join(f"{e['advantage']:+.2f}" for e in v) if v[0]["kept"] else "dropped (no spread)"])
    tab("groups", ["Group", "Rewards of the 8 attempts", "Advantages given to the 8 attempts"], rows, "lll")

    # --- readouts after one warm-up step (close to SFT) -----------------------------------------------------
    rows = []
    for env in ("sokoban", "nestful"):
        v = (fg if env == "sokoban" else g["nestful"])[1][0]
        acc = f"loop/acc_loop" if env == "sokoban" else "loop/acc_lb_loop"
        rows.append([esc(env), esc("agreement with taken action")] + [f"{v[f'loop/agree_loop{k}']:.2f}" for k in range(1, 5)])
        rows.append(["", "per-loop accuracy" if env == "sokoban" else "accuracy lower bound"]
                    + [f"{v[f'{acc}{k}']:.2f}" for k in range(1, 5)])
        rows.append(["", "mean log-prob of taken action"] + [f"{v[f'loop/logp_loop{k}']:.2f}" for k in range(1, 5)])
        hd = [f"{v[f'loop/hdelta_loop{k}']:.2f}" for k in range(1, 4)]
        rows.append(["", "$\\|h^{(k+1)}-h^{(k)}\\|/\\|h^{(k)}\\|$"] + hd + ["---"])
    tab("readouts", ["Env", "Readout", "Loop 1", "Loop 2", "Loop 3", "Loop 4"], rows, "llrrrr")
    N["valTurnsSok"] = f"{fg[1][0]['loop/turns']:.0f}"
    N["valTurnsNes"] = f"{g['nestful'][1][0]['loop/turns']:.0f}"

    v = fg[1][0]
    p_ = v["success_rate"]
    N.update(valAll=f"{100 * p_:.1f}", valEasy=f"{100 * v['success_rate/easy']:.0f}", valMed=f"{100 * v['success_rate/medium']:.0f}",
             valHard=f"{100 * v['success_rate/hard']:.0f}", valCi=f"{196 * math.sqrt(p_ * (1 - p_) / 300):.1f}",
             diffCi=f"{196 * math.sqrt(2 * p_ * (1 - p_) / 300):.1f}",
             valRollMin=f"{v['val_time_s'] / 60:.1f}", valReadMin=f"{v['loop/readout_s'] / 60:.1f}",
             valTotMin=f"{(v['val_time_s'] + v['loop/readout_s']) / 60:.1f}", agreeFour=f"{100 * v['loop/agree_loop4']:.0f}",
             fgStep=f"{fg[0]['step_s'] / 60:.1f}", frStep=f"{fr[0]['step_s'] / 60:.1f}", fgMem=f"{fg[0]['gpu_mem_peak_gb']:.1f}",
             fgGn=f"{fg[0]['update/grad_norm']:.3f}", frGn=f"{fr[0]['update/grad_norm']:.3f}",
             fgLoss=f"{fg[0]['update/pg_loss']:.3f}", fgSucc=f"{100 * fg[0]['train/success_rate']:.1f}",
             fgProbe=f"{fr[0]['update/probe_s']:.0f}")
    v = g["nestful"][1][0]
    N.update(nesVal=f"{v['success_rate'] * v['episodes']:.0f} of {v['episodes']:.0f}")

    # --- ETA --------------------------------------------------------------------------
    rows = []
    for env in ("sokoban", "nestful"):
        for p in eta["envs"][env]["phases"]:
            mix = ", ".join(f"{k} {v:.0%}".replace("%", r"\%") for k, v in p["mix"].items())
            rows.append([env, f"{p['steps']:.0f}", mix, f"{p['turns_per_episode']:.1f}", f"{p['rollout_s'] / 60:.1f}",
                         f"{p['update_s_low'] / 60:.1f}--{p['update_s_high'] / 60:.1f}",
                         f"{p['step_s_low'] / 60:.1f}--{p['step_s_high'] / 60:.1f}",
                         f"{p['step_s_sequential_high'] / 60:.1f}"])
    tab("eta_phases", ["Env", "Steps", "Task mix", "Turns/ep", "Rollout (min)", "Update (min)", "Step (min)", "Step, no batching (min)"],
        rows, "lrlrrrrr")
    rows = []
    tot_low = tot_high = 0.0
    for env in ("sokoban", "nestful"):
        e = eta["envs"][env]
        rows.append([env, f"{e['train_h_low']:.0f}--{e['train_h_high']:.0f}", f"{e['n_val']} $\\times$ {e['val_s_each'] / 60:.0f} min",
                     f"{e['val_h_total']:.1f}", f"{e['run_h_low']:.0f}--{e['run_h_high']:.0f}",
                     f"{e['run_h_low'] / 24:.1f}--{e['run_h_high'] / 24:.1f}"])
        tot_low += 2 * e["run_h_low"]
        tot_high += 2 * e["run_h_high"]
    rows.append([r"\textbf{4 runs, one after another}", "", "", "", f"{tot_low:.0f}--{tot_high:.0f}", f"{tot_low / 24:.0f}--{tot_high / 24:.0f}"])
    tab("eta_runs", ["Run (200 steps)", "Training (h)", "Validations", "Val (h)", "Total per run (h)", "Days"], rows, "lrrrrr")
    rows = []
    for s in BUDGETS:
        b = {env: budgets(eta["envs"][env], env)[s] for env in ("sokoban", "nestful")}
        lo, hi = 2 * (b["sokoban"][0] + b["nestful"][0]), 2 * (b["sokoban"][1] + b["nestful"][1])
        so, ne = b["sokoban"], b["nestful"]
        rng = lambda a, c: f"{a:.0f}--{c:.0f}"  # noqa: E731
        rows.append([f"{s}", f"{s * 128:,}".replace(",", "{,}"), rng(*so), rng(2 * so[0], 2 * so[1]), rng(3 * so[0], 3 * so[1]),
                     rng(2 * ne[0], 2 * ne[1]), rng(lo, hi)])
    tab("budget", ["Steps", "Episodes per run", "Sokoban, 1 run", "Sokoban, GRPO + RLTT", "Sokoban, + linear RLTT",
                   "NESTful, GRPO + RLTT", "All 4 main runs"], rows, "rrrrrrr")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3))
    for ax, env in zip(axes, ("sokoban", "nestful")):
        ph = eta["envs"][env]["phases"]
        lab = [f"phase {i + 1}\n({p['steps']:.0f} steps)" for i, p in enumerate(ph)]
        ro, up = [p["rollout_s"] / 60 for p in ph], [p["update_s_high"] / 60 for p in ph]
        ax.bar(lab, ro, width=0.5, color="#3987E5", label="rollouts")
        ax.bar(lab, up, width=0.5, bottom=ro, color="#EB6834", label="update (no groups dropped)", edgecolor="white", linewidth=1.2)
        for i, (a, b) in enumerate(zip(ro, up)):
            ax.text(i, a + b + 0.4, f"{a + b:.1f}", ha="center", fontsize=7)
        ax.set_title(env, fontsize=8.5)
        ax.set_ylim(0, max(a + b for a, b in zip(ro, up)) * 1.2)
        ax.set_ylabel("Minutes per step")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "step_time.pdf", bbox_inches="tight")
    fig.savefig(FIG / "step_time.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- numbers used in prose ---------------------------------------------------------
    es = eta["envs"]["sokoban"]
    en = eta["envs"]["nestful"]
    N.update({
        "sTokSok": f"{1000 * es['measured']['s_token']:.2f}", "sTokNes": f"{1000 * en['measured']['s_token']:.2f}",
        "sTurnBatSok": f"{es['measured']['s_turn_batched']:.2f}", "sTurnBatNes": f"{en['measured']['s_turn_batched']:.2f}",
        "sTurnSeqSok": f"{es['measured']['s_turn_sequential']:.2f}", "sTurnSeqNes": f"{en['measured']['s_turn_sequential']:.2f}",
        "runSokLow": f"{es['run_h_low']:.0f}", "runSokHigh": f"{es['run_h_high']:.0f}",
        "runNesLow": f"{en['run_h_low']:.0f}", "runNesHigh": f"{en['run_h_high']:.0f}",
        "allLow": f"{tot_low:.0f}", "allHigh": f"{tot_high:.0f}",
        "seqSok": f"{es['train_h_sequential_high']:.0f}", "seqNes": f"{en['train_h_sequential_high']:.0f}",
        "probeS": f"{eta['rltt_overheads']['probe_s']:.1f}",
        "updG": f"{eta['rltt_overheads']['update_s_grpo']:.1f}", "updR": f"{eta['rltt_overheads']['update_s_rltt_without_probe']:.1f}",
        "valSokMin": f"{es['val_s_each'] / 60:.0f}", "valNesMin": f"{en['val_s_each'] / 60:.0f}",
        "valNesMinEach": f"{en['val_s_each'] / 60:.0f}", "readoutSokMin": f"{es['val_readout_s_each'] / 60:.0f}",
        "gradExitFour": f"{100 * ge[4][1]:.0f}", "gradExitCos": f"{ge[4][2]:.3f}",
        "wExitEarly": f"{100 * sum(ge[k][0] for k in (1, 2, 3)):.0f}",
        "gradNesTwo": f"{100 * gn[2][1]:.0f}", "gradNesThree": f"{100 * gn[3][1]:.0f}", "gradNesFour": f"{100 * gn[4][1]:.0f}",
    })
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in N.items()))
    print("wrote", len(N), "macros,", len(list(TAB.glob('*.tex'))), "tables,", len(list(FIG.glob('*.pdf'))), "figures")


if __name__ == "__main__":
    main()
