#!/usr/bin/env python3
"""Build every figure, table and number of the RQ3 report (CPU only, from logged results).

    python experiments/rq3_depth_controller/analysis/rq3_report/make_all.py

Writes experiments/rq3_depth_controller/report/rq3_report/{figures,tables,numbers.tex}. Example boards are chosen by
fixed rules (first test board, in evaluation order, that meets the stated condition), never by hand.
"""

from __future__ import annotations

import json
import statistics as S
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq3charts as C  # noqa: E402
import rq3data as D  # noqa: E402
import rq3svg as K  # noqa: E402

sys.path.insert(0, str(D.ROOT))
from alc.controller.harness import compute_at, pareto_area, success_at  # noqa: E402

NUM: Dict[str, str] = {}
MAIN = "rq3_night_sokoban_lam0.2_ep_s0_best"       # best learned RL controller on test
ALT = "rq3_sweep_sokoban_lam0.3_s0_step30"         # cheapest useful RL controller (seed 0 only)


def num(name: str, value) -> None:
    if not name.isalpha():
        raise ValueError(name)
    if name in NUM:
        raise ValueError(f"number {name} defined twice")
    NUM[name] = str(value)


def pct(x, d=1) -> str:
    return f"{100 * x:.{d}f}"


def tex(s: str) -> str:
    return s.replace("_", r"\_").replace("λ", r"$\lambda$").replace("→", r"$\to$").replace("≥", r"$\geq$")


def table(stem: str, head: List[str], rows: List[Any], align: Optional[str] = None) -> None:
    out = D.REPORT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    body = [f"\\begin{{tabular}}{{{align or 'l' + 'r' * (len(head) - 1)}}}", "\\toprule", " & ".join(head) + r" \\", "\\midrule"]
    for r in rows:
        body.append(r if isinstance(r, str) else " & ".join(str(x) for x in r) + r" \\")
    (out / f"{stem}.tex").write_text("\n".join(body + ["\\bottomrule", "\\end{tabular}", ""]), encoding="utf-8")


def pv(p: float) -> str:
    return "$<$0.001" if p < .001 else f"{p:.3f}"


# ---------------------------------------------------------------------------------------------- policies
def policies() -> List[Tuple[str, str, str, str]]:
    """(summary key, label, family, kind) for every evaluated test policy, in table order."""
    out = [(k, v[0], "fixed", "point") for k, v in D.FIXED.items()]
    out += [(k, v[0], "gate", "point") for k, v in D.GATE.items()]
    out += [("oracle", "Oracle (checker search)", "oracle", "point")]
    out += [(k + "_argmax", v[0], "sup", "argmax") for k, v in D.SUP.items()]
    for k, (lab, fam) in D.RL.items():
        out += [(k + "_argmax", lab, fam, "argmax"), (k + "_sample", lab + ", sampled", fam, "sample")]
    return out


def main() -> None:
    SUM = D.summary()
    ST = D.state_level()
    POL = [p for p in policies() if p[0] in SUM]
    missing = [p[0] for p in policies() if p[0] not in SUM]
    if missing:
        raise SystemExit(f"missing episode summaries: {missing}")
    A = {k: SUM[k]["all"] for k, *_ in POL}

    # ------------------------------------------------------------------ main episode table
    rows = []
    for k, lab, fam, kind in POL:
        a = A[k]
        rows.append([tex(lab), f"{pct(a['success'])} [{pct(a['success_lo'])}, {pct(a['success_hi'])}]", f"{a['C_compute']:.3f}",
                     f"{a['flops_total'] / 1e12:.0f}", f"{a['mean_depth_turn']:.2f}", f"{a['turns']:.1f}",
                     " / ".join(pct(SUM[k][d]["success"], 0) for d in D.DIFFS)])
    table("main_episodes", ["Policy", "Success \\% [95\\% CI]", "$C_{\\mathrm{compute}}$", "TFLOPs/ep.", "Mean $d$", "Turns",
                            "Easy / med. / hard \\%"], rows, "lrrrrrr")

    fx = sorted([(A[f"fixed_d{d}"]["C_compute"], A[f"fixed_d{d}"]["success"], A[f"fixed_d{d}"]["flops_total"] / 1e12) for d in (1, 2, 3, 4)])
    fixC, fixS, fixF = [p[0] for p in fx], [p[1] for p in fx], [p[2] for p in fx]

    def fixed_at_c(c):
        return float(np.interp(c, fixC, fixS))

    def fixed_at_f(f):
        order = np.argsort(fixF)
        return float(np.interp(f, np.array(fixF)[order], np.array(fixS)[order]))

    # ------------------------------------------------------------------ matched compute + paired tests
    rows = []
    for k, lab, fam, kind in POL:
        if fam in ("fixed",) or kind == "sample":
            continue
        a = A[k]
        if k == "oracle":
            continue
        s3, s4 = D.paired(k, "fixed_d3"), D.paired(k, "fixed_d4")
        w3, l3, p3 = D.mcnemar(*s3)
        w4, l4, p4 = D.mcnemar(*s4)
        rows.append([tex(lab), pct(a["success"]), f"{a['C_compute']:.3f}", pct(fixed_at_c(a["C_compute"])),
                     ("$+$" if a["success"] >= fixed_at_c(a["C_compute"]) else "$-$") + f"{abs(100 * (a['success'] - fixed_at_c(a['C_compute']))):.1f}",
                     pct(fixed_at_f(a["flops_total"] / 1e12)), f"{w3}/{l3}", pv(p3), f"{w4}/{l4}", pv(p4)])
    table("matched", ["Policy", "Succ.", "$C$", "Fixed at $C$", "Diff.", "Fixed at FLOPs", "vs d3 won/lost", "$p$", "vs d4 won/lost", "$p$"],
          rows, "lrrrrrrrrr")

    m = A[MAIN + "_argmax"]
    alt = A[ALT + "_argmax"]
    num("mainSucc", pct(m["success"]))
    num("mainLo", pct(m["success_lo"]))
    num("mainHi", pct(m["success_hi"]))
    num("mainC", f"{m['C_compute']:.3f}")
    num("mainF", f"{m['flops_total'] / 1e12:.0f}")
    num("mainFixedAtC", pct(fixed_at_c(m["C_compute"])))
    num("mainGain", f"{100 * (m['success'] - fixed_at_c(m['C_compute'])):.1f}")
    num("altSucc", pct(alt["success"]))
    num("altLo", pct(alt["success_lo"]))
    num("altHi", pct(alt["success_hi"]))
    num("altC", f"{alt['C_compute']:.3f}")
    num("altF", f"{alt['flops_total'] / 1e12:.0f}")
    num("altFixedAtC", pct(fixed_at_c(alt["C_compute"])))
    num("altGain", f"{100 * (alt['success'] - fixed_at_c(alt['C_compute'])):.1f}")
    for d in (1, 2, 3, 4):
        a = A[f"fixed_d{d}"]
        w = "One Two Three Four".split()[d - 1]
        num(f"fix{w}Succ", pct(a["success"]))
        num(f"fix{w}F", f"{a['flops_total'] / 1e12:.0f}")
        num(f"fix{w}Lo", pct(a["success_lo"]))
        num(f"fix{w}Hi", pct(a["success_hi"]))
    for t in ("0.3", "0.5"):
        a = A[f"gate_{t}"]
        w = {"0.3": "Three", "0.5": "Five"}[t]
        num(f"gate{w}Succ", pct(a["success"]))
        num(f"gate{w}C", f"{a['C_compute']:.3f}")
        num(f"gate{w}F", f"{a['flops_total'] / 1e12:.0f}")
    o = A["oracle"]
    num("oracleSucc", pct(o["success"]))
    num("oracleC", f"{o['C_compute']:.3f}")
    num("oracleF", f"{o['flops_total'] / 1e12:.0f}")
    num("oracleSearchF", f"{o['flops_search'] / 1e12:.0f}")
    for k, w in (("supervised_sokoban_as4_argmax", "SupFour"), ("supervised_sokoban_drop_argmax", "SupDrop")):
        num(f"succ{w}", pct(A[k]["success"]))
        num(f"c{w}", f"{A[k]['C_compute']:.3f}")
        num(f"f{w}", f"{A[k]['flops_total'] / 1e12:.0f}")
    w3, l3, p3 = D.mcnemar(*D.paired(MAIN + "_argmax", "fixed_d3"))
    num("mainVsThreeWon", w3)
    num("mainVsThreeLost", l3)
    num("mainVsThreeP", pv(p3))
    ws, ls_, ps = D.mcnemar(*D.paired(MAIN + "_argmax", "supervised_sokoban_as4_argmax"))
    num("mainVsSupWon", ws)
    num("mainVsSupLost", ls_)
    num("mainVsSupP", pv(ps))
    num("mainFlopsSaveVsThree", f"{100 * (1 - m['flops_total'] / A['fixed_d3']['flops_total']):.0f}")
    num("mainCSaveVsThree", f"{100 * (1 - m['C_compute'] / A['fixed_d3']['C_compute']):.0f}")
    num("altFlopsShareOfThree", f"{100 * alt['flops_total'] / A['fixed_d3']['flops_total']:.0f}")
    num("altSuccShareOfThree", f"{100 * alt['success'] / A['fixed_d3']['success']:.0f}")

    # Pareto summary: fixed only vs fixed + learned (argmax); matched-success to d4
    fixed_pts = [(A[k]["C_compute"], A[k]["success"]) for k in D.FIXED]
    learned = [(A[k]["C_compute"], A[k]["success"]) for k, _, fam, kind in POL if fam in ("rl", "rl_turn", "sup") and kind == "argmax"]
    gates = [(A[k]["C_compute"], A[k]["success"]) for k in D.GATE]
    s4 = A["fixed_d4"]["success"]
    rows = []
    for lab, pts in (("Fixed depth only", fixed_pts), ("Fixed + exit gate", fixed_pts + gates), ("Fixed + learned controllers", fixed_pts + learned),
                     ("All deployable", fixed_pts + gates + learned)):
        ca = compute_at(pts, s4)
        rows.append([lab, pct(success_at(pts, 0.5) or 0), pct(success_at(pts, 0.625) or 0), pct(success_at(pts, 0.75) or 0),
                     f"{pareto_area(pts):.3f}", "--" if ca is None else f"{ca:.3f}", "--" if ca is None else f"{100 * (1 - ca):.0f}\\%"])
    table("frontier", ["Policies on the frontier", "Succ. at $C$=0.50", "at 0.625", "at 0.75", "Area", "$C$ to reach d4", "Saving vs d4"], rows,
          "lrrrrrr")
    ca_learn = compute_at(fixed_pts + learned, s4)
    ca_gate = compute_at(fixed_pts + gates, s4)
    num("frontierFixedArea", f"{pareto_area(fixed_pts):.3f}")
    num("frontierLearnedArea", f"{pareto_area(fixed_pts + learned):.3f}")
    num("frontierFixedAtHalf", pct(success_at(fixed_pts, 0.5) or 0))
    num("frontierLearnedAtSix", pct(success_at(fixed_pts + learned, 0.625) or 0))
    num("frontierFixedAtSix", pct(success_at(fixed_pts, 0.625) or 0))
    num("frontierLearnedAtHalf", pct(success_at(fixed_pts + learned, 0.5) or 0))
    num("learnedReachesFour", "no" if ca_learn is None or ca_learn >= 0.999 else f"{ca_learn:.3f}")
    num("gateReachFourC", "--" if ca_gate is None else f"{ca_gate:.3f}")
    num("gateReachFourSave", "--" if ca_gate is None else f"{100 * (1 - ca_gate):.0f}")

    # per-difficulty
    rows = []
    for k, lab, fam, kind in POL:
        if kind == "sample":
            continue
        rows.append([tex(lab)] + [f"{pct(SUM[k][d]['success'])} ({SUM[k][d]['C_compute']:.2f})" for d in D.DIFFS])
    table("by_difficulty", ["Policy", "Easy: succ. \\% ($C$)", "Medium", "Hard"], rows, "lrrr")

    # ------------------------------------------------------------------ Pareto figures
    P = []
    for k, lab, fam, kind in POL:
        a = A[k]
        short = {"fixed_d1": "d1", "fixed_d2": "d2", "fixed_d3": "d3", "fixed_d4": "d4", "oracle": "oracle",
                 MAIN + "_argmax": "λ=0.2", ALT + "_argmax": "λ=0.3 s0", "supervised_sokoban_as4_argmax": "sup",
                 "supervised_sokoban_drop_argmax": "sup-drop"}.get(k)
        P.append({"name": k, "fam": fam, "kind": kind, "C": a["C_compute"], "F": a["flops_total"] / 1e12, "s": a["success"],
                  "lo": a["success_lo"], "hi": a["success_hi"], "short": short, "short_f": short,
                  "off": {MAIN + "_argmax": (2, -12), "supervised_sokoban_as4_argmax": (-26, 4)}.get(k, (0, 0))})
    C.pareto(P)
    PD: Dict[str, Dict[str, Tuple[float, float, str, str]]] = {d: {} for d in D.DIFFS}
    for k, lab, fam, kind in POL:
        for d in D.DIFFS:
            PD[d][k] = (SUM[k][d]["C_compute"], SUM[k][d]["success"], fam, kind)
    C.pareto_by_difficulty(PD)

    # ------------------------------------------------------------------ state level
    stl = []
    srows = []
    order = (list(D.FIXED) + list(D.GATE) + ["oracle"] + [k + "_argmax" for k in D.SUP] +
             [f"unc_entropy_m{m_}" for m_ in ("1.5", "2", "2.5", "3", "3.5")] + [k + "_argmax" for k in D.RL])
    labels = {**{k: v[0] for k, v in {**D.FIXED, **D.GATE}.items()}, "oracle": "Oracle (labels v1)",
              **{k + "_argmax": v[0] for k, v in {**D.SUP, **D.RL}.items()},
              **{f"unc_entropy_m{m_}": f"Uncertainty (mean d {m_})" for m_ in ("1.5", "2", "2.5", "3", "3.5")}}
    fams = {**{k: "fixed" for k in D.FIXED}, **{k: "gate" for k in D.GATE}, "oracle": "oracle",
            **{k + "_argmax": "sup" for k in D.SUP}, **{k + "_argmax": v[1] for k, v in D.RL.items()},
            **{f"unc_entropy_m{m_}": "unc" for m_ in ("1.5", "2", "2.5", "3", "3.5")}}
    for k in order:
        if k not in ST:
            raise SystemExit(f"missing state-level summary for {k}")
        a = ST[k]["all"]
        stl.append((labels[k], fams[k], a["C_compute"], a["accuracy"]))
        f = lambda v, d=3: "--" if v is None else f"{v:.{d}f}"  # noqa: E731
        srows.append([tex(labels[k]), pct(a["accuracy"]), f(a["C_compute"]), f(a["mean_depth"], 2), f(a["spearman_oracle"], 2),
                      "--" if a["over_thinking"] is None else pct(a["over_thinking"], 0), "--" if a["under_thinking"] is None else pct(a["under_thinking"], 0),
                      " / ".join(f(a[f"depth_{t}"], 2) for t in D.TURN_TYPES)])
    C.state_level(stl)
    table("state_level", ["Policy", "Acc. \\%", "$C$", "Mean $d$", "$\\rho$", "Over \\%", "Under \\%", "Depth: plan / dep / rout / rec"], srows,
          "lrrrrrrr")
    for k, w in ((MAIN + "_argmax", "Main"), (ALT + "_argmax", "Alt"), ("supervised_sokoban_as4_argmax", "SupFour"),
                 ("supervised_sokoban_drop_argmax", "SupDrop")):
        num(f"rho{w}", f"{ST[k]['all']['spearman_oracle']:.2f}")
        num(f"stAcc{w}", pct(ST[k]["all"]["accuracy"]))
        num(f"stC{w}", f"{ST[k]['all']['C_compute']:.3f}")
    num("stAccOracle", pct(ST["oracle"]["all"]["accuracy"]))
    num("stAccFour", pct(ST["fixed_d4"]["all"]["accuracy"]))
    num("stAccThree", pct(ST["fixed_d3"]["all"]["accuracy"]))
    num("stAccGateThree", pct(ST["gate_0.3"]["all"]["accuracy"]))
    num("stCGateThree", f"{ST['gate_0.3']['all']['C_compute']:.3f}")
    num("rhoUncMax", f"{max(abs(ST[f'unc_entropy_m{m_}']['all']['spearman_oracle'] or 0) for m_ in ('1.5', '2', '2.5', '3', '3.5')):.2f}")

    # confusion matrices + brain alignment (state rows)
    def state_matrix(policy: str, name: str):
        rows_ = D.state_rows(policy, name)
        if not rows_:
            raise SystemExit(f"no state rows for {policy} ({name})")
        mtx = np.zeros((4, 5))
        bycat: Dict[int, List[int]] = defaultdict(list)
        for r in rows_:
            j = 4 if r["oracle_depth"] == "none" else int(r["oracle_depth"]) - 1
            mtx[int(r["depth"]) - 1, j] += 1
            bycat[j].append(int(r["depth"]))
        return mtx, [float(np.mean(bycat[j])) for j in range(5)]

    mats, cats = [], []
    for pol, name, lab, fam in ((MAIN + "_argmax", "test_v1_rl", "RL λ=0.2", "rl"), (ALT + "_argmax", "test_v1_rl", "RL λ=0.3 seed 0", "rl"),
                                ("supervised_sokoban_as4_argmax", "test_v1_learned", "supervised (none→4)", "sup"),
                                ("supervised_sokoban_drop_argmax", "test_v1_learned", "supervised (none dropped)", "sup")):
        mtx, cat = state_matrix(pol, name)
        if lab.startswith("supervised (none dropped)"):
            cats.append((lab, "unc", cat))
        else:
            cats.append((lab, fam, cat))
        if "dropped" not in lab:
            mats.append((lab, mtx))
    C.chosen_vs_oracle(mats)
    diffs = [("RL λ=0.2", "rl", [SUM[MAIN + "_argmax"][d]["mean_depth_turn"] for d in D.DIFFS]),
             ("RL λ=0.3 seed 0", "rl", [SUM[ALT + "_argmax"][d]["mean_depth_turn"] for d in D.DIFFS]),
             ("supervised (none→4)", "sup", [SUM["supervised_sokoban_as4_argmax"][d]["mean_depth_turn"] for d in D.DIFFS]),
             ("oracle (episodes)", "oracle", [SUM["oracle"][d]["mean_depth_turn"] for d in D.DIFFS])]
    C.brain_alignment(cats, diffs)
    for (lab, fam, cat), w in zip(cats, ("Main", "Alt", "SupFour", "SupDrop")):
        num(f"cat{w}Trivial", f"{cat[0]:.2f}")
        num(f"cat{w}Hard", f"{(cat[2] + cat[3]) / 2:.2f}")
        num(f"cat{w}None", f"{cat[4]:.2f}")
    for d in D.DIFFS:
        num(f"diffMain{d.capitalize()}", f"{SUM[MAIN + '_argmax'][d]['mean_depth_turn']:.2f}")
        num(f"diffAlt{d.capitalize()}", f"{SUM[ALT + '_argmax'][d]['mean_depth_turn']:.2f}")

    # depth by turn type / index (episodes)
    bt = [("RL λ=0.2", "rl", MAIN + "_argmax"), ("RL λ=0.3 seed 0", "rl", ALT + "_argmax"),
          ("supervised (none→4)", "sup", "supervised_sokoban_as4_argmax"), ("oracle (checker)", "oracle", "oracle")]
    C.depth_by_turn_type([(lab, fam, {t: SUM[k]["all"][f"depth_{t}"] for t in D.TURN_TYPES}) for lab, fam, k in bt])
    for t in D.TURN_TYPES:
        num(f"ttMain{t.capitalize()}", f"{SUM[MAIN + '_argmax']['all'][f'depth_{t}']:.2f}")
        num(f"ttAlt{t.capitalize()}", f"{SUM[ALT + '_argmax']['all'][f'depth_{t}']:.2f}")
        num(f"ttOracle{t.capitalize()}", f"{SUM['oracle']['all'][f'depth_{t}']:.2f}")
    idx = []
    for lab, fam, k in bt:
        ys = [SUM[k]["all"].get(f"depth_t{i}") for i in range(15)]
        idx.append((lab, fam, [y for y in ys if y is not None]))
    C.depth_by_turn_index(idx)
    num("idxMainFirst", f"{SUM[MAIN + '_argmax']['all']['depth_t0']:.2f}")
    num("idxMainLater", f"{np.mean([SUM[MAIN + '_argmax']['all'][f'depth_t{i}'] for i in range(5, 10)]):.2f}")

    # ------------------------------------------------------------------ training runs
    trows = []
    for run, desc in D.RUNS.items():
        tl, vl, cfg = D.train_log(run), D.val_log(run), D.run_config(run)
        if not tl:
            raise SystemExit(f"no training log for {run}")
        lam_ = float(cfg.get("lam", 0))
        # the same rule for every run (the first runs predate ckpt/best.pt): max of val success − λ·C over steps ≥ 1
        cand = [r for r in vl if r["step"] >= 1]
        b = max(cand, key=lambda r: (r["val/success"] - lam_ * r["val/C_compute"], -r["step"])) if cand else None
        last = vl[-1]
        tested = {"rq3_sweep_sokoban_lam0.1_s0": "30$^\\dagger$", "rq3_sweep_sokoban_lam0.3_s0": "30$^\\dagger$",
                  "rq3_rerun_sokoban_lam0.3_rtg_s0": "best", "rq3_night_sokoban_lam0.3_turnep_s0": "best",
                  "rq3_night_sokoban_lam0.3_ep_s1": "best", "rq3_night_sokoban_lam0.2_ep_s0": "best"}.get(run, "--")
        trows.append([tex(desc), cfg.get("lam"), cfg.get("seed", 0), tl[-1]["step"], f"{sum(r['t_step_s'] for r in tl) / 3600:.1f}",
                      f"{pct(vl[0]['val/success'])} / {vl[0]['val/C_compute']:.2f}",
                      "--" if b is None else f"{b['step']}: {pct(b['val/success'])} / {b['val/C_compute']:.2f}",
                      f"{pct(last['val/success'])} / {last['val/C_compute']:.2f}",
                      f"{tl[-1]['frac_d1']:.2f}", tested])
    table("runs", ["Run", "$\\lambda$", "Seed", "Steps", "Train h", "Val @0", "Best val by rule (step: succ. / $C$)", "Val @end",
                   "End share d1", "Tested"], trows, "lrrrrrrrrr")
    show = [("episode λ=0.1", "rq3_sweep_sokoban_lam0.1_s0"), ("episode λ=0.3", "rq3_sweep_sokoban_lam0.3_s0"),
            ("episode λ=0.2", "rq3_night_sokoban_lam0.2_ep_s0"), ("episode λ=0.3, seed 1", "rq3_night_sokoban_lam0.3_ep_s1"),
            ("per-turn, turn scale", "rq3_rerun_sokoban_lam0.3_rtg_s0"), ("per-turn, episode scale", "rq3_night_sokoban_lam0.3_turnep_s0")]
    C.training_curves([(t, D.train_log(r), D.val_log(r)) for t, r in show])
    C.seeds([("λ=0.3 seed 0", "#EB6834", D.val_log("rq3_sweep_sokoban_lam0.3_s0")),
             ("λ=0.3 seed 1", "#104281", D.val_log("rq3_night_sokoban_lam0.3_ep_s1")),
             ("λ=0.2 seed 0", "#1BAF7A", D.val_log("rq3_night_sokoban_lam0.2_ep_s0"))])
    pil0, pil1 = D.train_log("rq3_pilot_sokoban_lam0_s0"), D.train_log("rq3_pilot_sokoban_lam0.1_s0")
    num("pilotZeroEndDepth", f"{pil0[-1]['mean_depth']:.2f}")
    num("pilotZeroEndZv", pct(pil0[-1]["zero_var_frac"], 0))
    num("pilotOneEndDepth", f"{pil1[-1]['mean_depth']:.2f}")
    num("pilotOneEndH", f"{pil1[-1]['entropy']:.2f}")
    for run, w in (("rq3_sweep_sokoban_lam0.1_s0", "SweepOne"), ("rq3_sweep_sokoban_lam0.3_s0", "SweepThree"),
                   ("rq3_night_sokoban_lam0.2_ep_s0", "NightTwo"), ("rq3_rerun_sokoban_lam0.3_rtg_s0", "Rerun"),
                   ("rq3_night_sokoban_lam0.3_turnep_s0", "TurnEp"), ("rq3_night_sokoban_lam0.3_ep_s1", "SeedOne")):
        vl, tl = D.val_log(run), D.train_log(run)
        num(f"finalVal{w}", pct(vl[-1]["val/success"]))
        num(f"finalDone{w}", f"{tl[-1]['frac_d1']:.2f}")
        s30 = next((r for r in vl if r["step"] == 30), None)
        num(f"valThirty{w}", pct(s30["val/success"]) if s30 else "--")
        num(f"valThirtyC{w}", f"{s30['val/C_compute']:.2f}" if s30 else "--")

    # collapse mechanism (per-turn credit, turn scale): spread of G_t by turn index, steps 1-10
    lam = 0.3
    groups: Dict[Tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in D.rollouts("rq3_rerun_sokoban_lam0.3_rtg_s0"):
        if r["step"] <= 10:
            groups[(r["step"], r["group_id"])].append(r)
    cells: Dict[int, List[Tuple[float, bool]]] = defaultdict(list)
    for eps in groups.values():
        G = []
        for e in eps:
            n = e["gen_tokens_per_turn"]
            tot = max(1, sum(n))
            d = e["depths_per_turn"]
            c = [lam * dk * nk / (4 * tot) for dk, nk in zip(d, n)]
            g, acc = [], 0.0
            for t in range(len(d) - 1, -1, -1):
                acc += (1.0 if (e["solved"] and t == len(d) - 1) else 0.0) - 0.01 - c[t]
                g.append(acc)
            G.append((g[::-1], e["solved"]))
        for t in range(max(len(g) for g, _ in G)):
            v = [(g[t], s) for g, s in G if len(g) > t]
            if len(v) >= 2:
                cells[t].append((S.stdev([x for x, _ in v]), any(s for _, s in v)))
    cm = [(t, S.median(x for x, _ in cells[t]), sum(1 for _, s in cells[t] if s) / len(cells[t])) for t in sorted(cells) if t < 10]
    C.collapse_mechanism(cm)
    num("stdTurnZero", f"{cm[0][1]:.3f}")
    num("stdTurnNine", f"{cm[-1][1]:.4f}")
    num("stdRatio", f"{cm[0][1] / cm[-1][1]:.0f}")
    num("solvedCellsZero", pct(cm[0][2], 0))
    num("solvedCellsNine", pct(cm[-1][2], 0))

    # ------------------------------------------------------------------ hyperparameters, labels, compute
    cfg = D.run_config("rq3_night_sokoban_lam0.2_ep_s0")
    hp = [("Backbone", "ouro\\_sft (Ouro-1.4B + SFT LoRA), frozen, bf16"), ("Depths", "$d\\in\\{1,2,3,4\\}$ (exit gate off)"),
          ("Controller", "LayerNorm(2048) $\\oplus$ budget (1) $\\oplus$ role emb. (16) $\\to$ 256 $\\to$ 4; 0.53M params"),
          ("Tasks per step $B$ / group $G$", f"{cfg['tasks_per_step']} / {cfg['group_size']} (128 episodes)"),
          ("Steps", cfg["steps"]), ("Optimiser", f"Adam, lr {cfg['lr']:g}, grad clip {cfg['grad_clip']:g}"),
          ("Entropy bonus $\\eta$", f"{cfg['eta0']:g} $\\to$ 0 linearly"), ("Backbone decoding", "greedy (depth choices are the only randomness)"),
          ("Curriculum", "easy for 30\\% of steps, then easy/medium 50/50; hard never trained"),
          ("Validation", f"every {cfg['val_every']} steps, {cfg['val_n_per_diff']} val tune boards per difficulty, argmax + sampled"),
          ("Checkpoint selection", "max of val success $-\\lambda\\cdot C$ (argmax), steps $\\geq$ 1"),
          ("Generation batch", f"{cfg['batch_size']} rows, {cfg['max_batch_tokens']} padded tokens"),
          ("Loop-1 reuse", "on (controller adds no FLOPs)")]
    table("hyper", ["Setting", "Value"], [[a, b] for a, b in hp], "ll")

    meta = json.loads((D.RESULTS / "oracle_labels_val_meta.json").read_text())
    sk = meta["per_env"]["sokoban"]
    num("valStates", f"{sk['states']:,}".replace(",", "{,}"))
    num("valExcluded", meta["excluded_identical_to_test"])
    num("valFit", f"{sk['roles']['fit']:,}".replace(",", "{,}"))
    num("valEs", f"{sk['roles']['fit_es']:,}".replace(",", "{,}"))
    num("valTune", f"{sk['roles']['tune']:,}".replace(",", "{,}"))
    man = json.loads((D.RESULTS / "label_states_manifest.json").read_text())
    num("testStates", f"{man['files']['labels']['unique_state_hash']:,}".replace(",", "{,}"))

    # ------------------------------------------------------------------ diagrams + qualitative
    K.pipeline_diagram()
    K.controller_diagram()
    K.training_diagram()
    E = {k: D.episodes(k) for k in (MAIN + "_argmax", ALT + "_argmax", "fixed_d2", "fixed_d3", "fixed_d4",
                                    "rq3_rerun_sokoban_lam0.3_rtg_s0_best_argmax", "supervised_sokoban_as4_argmax")}
    n = len(E["fixed_d3"])
    for k, v in E.items():
        if [r["instance_id"] for r in v] != [r["instance_id"] for r in E["fixed_d3"]]:
            raise SystemExit(f"{k} is not aligned with fixed_d3")
    K.legend_board(E["fixed_d3"][0])
    ex: Dict[str, str] = {}

    def first(cond):
        return next(i for i in range(n) if cond(i))

    # Q1: medium board, RL λ=0.2 solves, fixed d2 fails, fixed d3 solves
    i1 = first(lambda i: E["fixed_d3"][i]["difficulty"] == "medium" and E[MAIN + "_argmax"][i]["solved"] and not E["fixed_d2"][i]["solved"]
               and E["fixed_d3"][i]["solved"])
    rec = E["fixed_d3"][i1]
    K.film("svg_q1_same_board", f"Same test board, four policies ({rec['instance_id']})",
           "Rule: first medium test board where RL λ=0.2 solves, fixed d=2 fails and fixed d=3 solves. Frame colour = depth of that turn.",
           [("Fixed d=2", "#52514E", E["fixed_d2"][i1]), ("RL λ=0.2 (step 10)", "#EB6834", E[MAIN + "_argmax"][i1]),
            ("Fixed d=3", "#52514E", E["fixed_d3"][i1]), ("Fixed d=4", "#52514E", E["fixed_d4"][i1])])
    ex["q1"] = rec["instance_id"]
    # Q2: cheap success of RL λ=0.3 seed 0
    i2 = first(lambda i: E[ALT + "_argmax"][i]["solved"] and E[ALT + "_argmax"][i]["C_compute"] <= 0.5 and E[ALT + "_argmax"][i]["turns"] >= 5)
    K.film("svg_q2_cheap_success", f"A cheap solve by RL λ=0.3 seed 0 ({E['fixed_d3'][i2]['instance_id']})",
           "Rule: first test board solved by RL λ=0.3 (step 30) with C_compute ≤ 0.5 and at least 5 moves; fixed d=3 shown for comparison.",
           [("RL λ=0.3 seed 0 (step 30)", "#EB6834", E[ALT + "_argmax"][i2]), ("Fixed d=3", "#52514E", E["fixed_d3"][i2])])
    ex["q2"] = E["fixed_d3"][i2]["instance_id"]

    # Q3: RL λ=0.2 fails because a shallow move deadlocks, fixed d3 solves
    def shallow_dead(i):
        r = E[MAIN + "_argmax"][i]
        if r["solved"] or not E["fixed_d3"][i]["solved"]:
            return False
        rp = D.replay(r["seed"], r["difficulty"], r["actions"])
        for t, inf in enumerate(rp["infos"]):
            if K.move_kind(inf) == "dead":
                return r["depths_per_turn"][t] <= 2
        return False

    i3 = first(shallow_dead)
    K.film("svg_q3_shallow_deadlock", f"A shallow turn that loses the board ({E['fixed_d3'][i3]['instance_id']})",
           "Rule: first test board where RL λ=0.2 fails, its deadlocking move was made at d ≤ 2, and fixed d=3 solves the board.",
           [("RL λ=0.2 (step 10)", "#EB6834", E[MAIN + "_argmax"][i3]), ("Fixed d=3", "#52514E", E["fixed_d3"][i3])])
    ex["q3"] = E["fixed_d3"][i3]["instance_id"]
    # Q4: a collapsed controller on the Q1 board
    K.film("svg_q4_collapsed", f"A collapsed controller on the board of Figure Q1 ({rec['instance_id']})",
           "Per-turn credit with turn-scale normalisation, best checkpoint (step 30): almost every turn at d=1.",
           [("RL per-turn, turn scale (step 30)", "#9b59b6", E["rq3_rerun_sokoban_lam0.3_rtg_s0_best_argmax"][i1]),
            ("RL λ=0.2 (step 10)", "#EB6834", E[MAIN + "_argmax"][i1])])
    # counts behind the qualitative section
    dead_shallow = dead_total = 0
    for i in range(n):
        r = E[MAIN + "_argmax"][i]
        if r["solved"]:
            continue
        rp = D.replay(r["seed"], r["difficulty"], r["actions"])
        for t, inf in enumerate(rp["infos"]):
            if K.move_kind(inf) == "dead":
                dead_total += 1
                dead_shallow += r["depths_per_turn"][t] <= 2
                break
    num("deadTotalMain", dead_total)
    num("deadShallowMain", dead_shallow)
    num("failMain", sum(1 for r in E[MAIN + "_argmax"] if not r["solved"]))
    wins = [i for i in range(n) if E[MAIN + "_argmax"][i]["solved"] and not E["fixed_d3"][i]["solved"]]
    losses = [i for i in range(n) if E["fixed_d3"][i]["solved"] and not E[MAIN + "_argmax"][i]["solved"]]
    num("qWins", len(wins))
    num("qLosses", len(losses))
    (D.REPORT / "tables" / "examples.json").write_text(json.dumps(ex, indent=2))

    # prompt example (first Sokoban test state, verbatim from RQ1's state file)
    st0 = json.loads(open(D.ROOT / "outputs/rq1_depth_sweep/eval_b_states.jsonl").readline())
    lines_ = []
    for msg in st0["messages"]:
        lines_.append(f"[{msg['role']}]")
        lines_ += msg["content"].splitlines()
    lines_.append("[assistant] " + st0["prefill"])
    # the typewriter font has no "√" (box on target): printed as "v/" (noted above the listing)
    import textwrap

    wrapped = [w for ln in lines_ for w in (textwrap.wrap(ln, 105, subsequent_indent="    ", break_long_words=False) or [""])]
    (D.REPORT / "tables" / "prompt_example.txt").write_text("\n".join(wrapped).replace("√", "v/") + "\n", encoding="utf-8")  # long lines wrapped

    # ------------------------------------------------------------------ numbers.tex
    lines = ["% generated by analysis/rq3_report/make_all.py; do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(NUM.items())]
    (D.REPORT / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(NUM)} numbers, tables and figures written to {D.REPORT}")


if __name__ == "__main__":
    main()
