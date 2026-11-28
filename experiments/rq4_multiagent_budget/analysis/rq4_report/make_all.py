#!/usr/bin/env python3
"""Build every figure, table and number of the RQ4 report (CPU only, from logged results).

    python experiments/rq4_multiagent_budget/analysis/rq4_report/make_all.py

Writes experiments/rq4_multiagent_budget/report/rq4_report/{figures,tables,numbers.tex}. Example episodes are chosen by
fixed rules (first test board, in evaluation order, that meets the stated condition).
"""

from __future__ import annotations

import json
import statistics as S
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq4charts as C  # noqa: E402
import rq4data as D  # noqa: E402
import rq4svg as K  # noqa: E402

NUM: Dict[str, str] = {}
CAPPED = [("single_d2", "Single agent, d=2", "single"), ("single_d3", "Single agent, d=3", "single"),
          ("single_ctrl_rq3_night_sokoban_lam0.2_ep_s0_best", "Single agent, RQ3 controller", "single"),
          ("team_P2E2V2", "Team P2/E2/V2", "team"), ("team_P3E1V3", "Team P3/E1/V3", "team"),
          ("team_P4E1V2", "Team P4/E1/V2", "team"), ("noval_P3E1", "No validator P3/E1", "noval")]
ABL = [("single_d3_Ebase", "Single, base, d=3", "base"), ("single_d3", "Single, SFT, d=3", "sft"),
       ("single_d3_Erl", "Single, RL, d=3", "rl"), ("team_P3E3V3_Pbase_Ebase_Vbase", "Team: P,V base + E base", "base"),
       ("team_P3E3V3_Pbase_Esft_Vbase", "Team: P,V base + E SFT", "sft"), ("team_P3E3V3_Pbase_Erl_Vbase", "Team: P,V base + E RL", "rl"),
       ("team_P3E3V3", "Team: all SFT (P3/E3/V3)", "team")]
TAGS = ("base", "sft", "rl")


def num(name: str, value) -> None:
    if not name.isalpha():
        raise ValueError(name)
    if name in NUM:
        raise ValueError(f"number {name} defined twice")
    NUM[name] = str(value)


def pct(x, d=1) -> str:
    return "--" if x is None else f"{100 * x:.{d}f}"


def f3(x, d=3) -> str:
    return "--" if x is None else f"{x:.{d}f}"


def table(stem: str, head: List[str], rows: List[Any], align: Optional[str] = None) -> None:
    out = D.REPORT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    body = [f"\\begin{{tabular}}{{{align or 'l' + 'r' * (len(head) - 1)}}}", "\\toprule", " & ".join(head) + r" \\", "\\midrule"]
    for r in rows:
        body.append(r if isinstance(r, str) else " & ".join(str(x) for x in r) + r" \\")
    (out / f"{stem}.tex").write_text("\n".join(body + ["\\bottomrule", "\\end{tabular}", ""]), encoding="utf-8")


def plan_following(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """Rebuild the active plan at every executed move: does the executor play the plan's next move, and are those moves
    optimal (strict checker) compared with moves off the plan?"""
    from alc.multiagent.roles import parse_move

    fol = off = fol_ok = off_ok = none = 0
    for r in rows:
        plans = {p["env_turn"]: p["plan"] for p in (r["plans"] or [])}
        cur: List[str] = []
        for t, (a, c) in enumerate(zip(r["actions"], r["correct"])):
            if t in plans:
                cur = list(plans[t])
            m = parse_move(a)
            if not cur:
                none += 1
            elif m == cur[0]:
                fol, fol_ok, cur = fol + 1, fol_ok + bool(c), cur[1:]
            else:
                off, off_ok, cur = off + 1, off_ok + bool(c), []
    tot = max(1, fol + off + none)
    return {"follow": fol / tot, "follow_ok": fol_ok / max(1, fol), "off": off / tot, "off_ok": off_ok / max(1, off), "n": fol + off + none}


def W(tag: str) -> str:
    return {"base": "Base", "sft": "Sft", "rl": "Rl"}[tag]


def main() -> None:
    # ------------------------------------------------------------------ probes
    PV = {t: D.probe("validator", t) for t in TAGS}
    PP = {t: D.probe("planner", t) for t in TAGS}
    for t in TAGS:
        if len(PV[t]) != 4 or len(PP[t]) != 4:
            raise SystemExit(f"probe for {t} incomplete")
    rows = []
    for t in TAGS:
        for r in PV[t]:
            rows.append([D.BACKBONE_NAMES[t].replace("_", "\\_"), int(r["depth"]), pct(r["approve_good"]), pct(r["reject_bad"]),
                         pct(r["reject_deadlock"]), pct(r["reject_non_optimal"]), pct(r["reject_bump"]), f3(r["balanced_accuracy"])])
    table("probe_validator", ["Backbone", "$d$", "Approve good \\%", "Reject bad \\%", "Deadlock", "Non-opt.", "Bump", "Bal. acc."], rows,
          "lrrrrrrr")
    rows = []
    for t in TAGS:
        for r in PP[t]:
            rows.append([D.BACKBONE_NAMES[t].replace("_", "\\_"), int(r["depth"]), pct(r["parse_rate"]), f"{r['mean_len']:.2f}",
                         pct(r["first_ok"]), f"{r['mean_optimal_prefix']:.2f}"])
    table("probe_planner", ["Backbone", "$d$", "Parsed \\%", "Mean length", "First move optimal \\%", "Optimal prefix"], rows, "lrrrrr")
    sft_ref = [r["single_move_acc"] for r in PP["sft"]]
    table("probe_executor_ref", ["", "$d=1$", "$d=2$", "$d=3$", "$d=4$"],
          [["SFT executor: its own move optimal \\% (same states)"] + [pct(x) for x in sft_ref]], "lrrrr")
    C.probe_validator(PV)
    C.probe_planner(PP, sft_ref)
    for t in TAGS:
        ba = [r["balanced_accuracy"] for r in PV[t]]
        num(f"probeBalMin{W(t)}", f"{min(ba):.2f}")
        num(f"probeBalMax{W(t)}", f"{max(ba):.2f}")
        num(f"probePlanFirstDThree{W(t)}", pct(PP[t][2]["first_ok"]))
        num(f"probePlanFirstDFour{W(t)}", pct(PP[t][3]["first_ok"]))
        num(f"probePlanParseDThree{W(t)}", pct(PP[t][2]["parse_rate"]))
        num(f"probePlanLenDFour{W(t)}", f"{PP[t][3]['mean_len']:.2f}")
    num("probeExecDThree", pct(sft_ref[2]))
    num("probeExecDFour", pct(sft_ref[3]))
    nv = PV["sft"][0]["n_states"]
    num("probeStates", int(nv))
    pr = D.probe_rows("validator", "sft")
    kinds = defaultdict(int)
    for r in pr:
        if r["depth"] == 1 and r["which"] == "bad":
            kinds[r["bad_kind"]] += 1
    num("probeDead", kinds["deadlock"])
    num("probeNonopt", kinds["non_optimal"])
    num("probeBump", kinds["bump"])

    # ------------------------------------------------------------------ capped conditions (SFT backbone, budget B)
    budget = json.loads((D.RESULTS / "budget.json").read_text())
    num("budgetB", f"{budget['B']:.0f}")
    num("budgetQOne", f"{budget['cost_quantiles'][0]:.0f}")
    num("budgetQThree", f"{budget['cost_quantiles'][2]:.0f}")
    num("budgetValSucc", pct(budget["success"]))
    num("budgetN", budget["n_episodes"])
    SM = D.team_summary("test_n100")
    rows, pts, alloc = [], [], []
    for key, lab, kind in CAPPED:
        a = SM[key]["all"]
        rows.append([lab, f"{pct(a['success'])} [{pct(a['success_lo'])}, {pct(a['success_hi'])}]", f3(a["C_compute"]),
                     f"{a['flops_total_T']:.0f}", " / ".join(pct(SM[key][d]["success"], 0) for d in D.DIFFS), f"{a['moves']:.1f}",
                     pct(a.get("exhausted_rate"), 0) if a.get("exhausted_rate") is not None else "--"])
        pts.append((lab.replace("Single agent, ", "").replace("Team ", "").replace("No validator ", "noval "), kind, a["C_compute"],
                    a["flops_total_T"], a["success"], a["success_lo"], a["success_hi"]))
        if kind != "single":
            alloc.append((lab, {r: a.get(f"share_{r}") for r in ("planner", "executor", "validator")},
                          {r: a.get(f"depth_{r}") for r in ("planner", "executor", "validator")}))
    table("conditions", ["Condition (SFT backbone, budget $B$)", "Success \\% [95\\% CI]", "$C_{\\mathrm{compute}}$", "TFLOPs/ep.",
                         "Easy / med. / hard", "Moves", "Budget out"], rows, "lrrrrrr")
    curve = [(D.rq3_single(f"fixed_d{d}")["C_compute"], D.rq3_single(f"fixed_d{d}")["flops_T"], D.rq3_single(f"fixed_d{d}")["success"])
             for d in (1, 2, 3, 4)]
    C.conditions(pts, curve)
    C.role_allocation(alloc)
    rows = []
    for key, lab, kind in CAPPED:
        a = SM[key]["all"]
        if kind == "single":
            continue
        rows.append([lab] + [f"{pct(a.get('share_' + r), 0)} / {f3(a.get('depth_' + r), 2)}" if a.get("share_" + r) is not None else "--"
                             for r in ("planner", "executor", "validator")] +
                    [f3(a.get("ratio_PE"), 2), f3(a.get("ratio_VE"), 2), f"{a.get('turns_planner') or 0:.1f}",
                     pct(a.get("plan_first_ok"), 0) if a.get("plan_first_ok") is not None else "--"])
    table("allocation", ["Condition", "Planner: share / $d$", "Executor", "Validator", "P/E", "V/E", "Plans/ep.", "Plan first ok \\%"],
          rows, "lrrrrrrr")
    rows = []
    for key, lab, kind in CAPPED:
        a = SM[key]["all"]
        if not a.get("val_n"):
            continue
        tp, fp, fn, tn = (int(a[k]) for k in ("val_tp", "val_fp", "val_fn", "val_tn"))
        base_bad = (tp + fn) / max(1, tp + fp + fn + tn)
        rows.append([lab, int(a["val_n"]), pct(base_bad, 0), pct(a["val_reject_rate"], 0), f"{tp} / {fp} / {fn} / {tn}",
                     pct(a.get("val_precision"), 0), pct(a.get("val_recall"), 0), pct(a.get("val_deadlock_recall"), 0),
                     pct(a.get("retry_rate"), 0), pct(a.get("retry_correct"), 0)])
    table("validator_confusion", ["Condition", "Checks", "Bad proposals \\%", "Rejected \\%", "TP / FP / FN / TN", "Precision", "Recall",
                                  "Deadlock recall", "Retry rate", "Retry correct"], rows, "lrrrrrrrrr")
    for key, w in (("single_d3", "SingleThree"), ("single_ctrl_rq3_night_sokoban_lam0.2_ep_s0_best", "SingleCtrl"),
                   ("single_d2", "SingleTwo"), ("team_P2E2V2", "TeamTwo"), ("team_P3E1V3", "TeamPThree"),
                   ("team_P4E1V2", "TeamPFour"), ("noval_P3E1", "Noval")):
        a = SM[key]["all"]
        num(f"succ{w}", pct(a["success"]))
        num(f"c{w}", f3(a["C_compute"]))
        num(f"f{w}", f"{a['flops_total_T']:.0f}")
        if a.get("exhausted_rate") is not None:
            num(f"exh{w}", pct(a["exhausted_rate"], 0))
        if a.get("share_planner") is not None:
            num(f"shareP{w}", pct(a["share_planner"], 0))
        if a.get("val_n"):
            num(f"valPrec{w}", pct(a["val_precision"], 0))
            num(f"valRej{w}", pct(a["val_reject_rate"], 0))
            num(f"retry{w}", pct(a["retry_rate"], 0))
            tp, fp, fn, tn = (a[k] for k in ("val_tp", "val_fp", "val_fn", "val_tn"))
            num(f"badBase{w}", pct((tp + fn) / max(1, tp + fp + fn + tn), 0))
        if a.get("plan_first_ok") is not None:
            num(f"planOk{w}", pct(a["plan_first_ok"], 0))
    for p in ("fixed_d3", "rq3_night_sokoban_lam0.2_ep_s0_best_argmax"):
        s = D.rq3_single(p)
        num("rqThreeSubset" + ("FixedThree" if p == "fixed_d3" else "Ctrl"), pct(s["success"]))

    # depth timeline (budget soft cap)
    tl = []
    for key, lab in (("team_P2E2V2", "Team P2/E2/V2 (budget B)"), ("team_P3E1V3", "Team P3/E1/V3 (budget B)")):
        rows_ = D.team_rows(key)
        d = {}
        for role in ("planner", "executor", "validator"):
            by = defaultdict(list)
            for r in rows_:
                for t in r["role_turns"]:
                    if t["role"] == role and t["env_turn"] < 20:
                        by[t["env_turn"]].append(t["depth"])
            d[role] = [S.mean(by[i]) for i in range(20) if by.get(i)]
        tl.append((lab, d))
    C.depth_timeline(tl)

    # ------------------------------------------------------------------ backbone ablation (no budget cap)
    AB = D.team_summary("test_n100_ablation")
    missing = [k for k, *_ in ABL if k not in AB]
    if missing:
        raise SystemExit(f"ablation results missing: {missing}")
    rows, bars = [], []
    for key, lab, col in ABL:
        a = AB[key]["all"]
        rows.append([lab, f"{pct(a['success'])} [{pct(a['success_lo'])}, {pct(a['success_hi'])}]", f3(a["C_compute"]), f"{a['flops_total_T']:.0f}",
                     " / ".join(pct(AB[key][d]["success"], 0) for d in D.DIFFS), f"{a['moves']:.1f}",
                     pct(a.get("val_reject_rate"), 0) if a.get("val_n") else "--",
                     pct(a.get("val_recall"), 0) if a.get("val_n") else "--",
                     pct(a.get("plan_first_ok"), 0) if a.get("plan_first_ok") is not None else "--"])
        bars.append((lab.replace("Team: ", "").replace(" (P3/E3/V3)", ""), col, a["success"], a["success_lo"], a["success_hi"]))
    table("ablation", ["Condition (all roles $d=3$, no cap)", "Success \\% [95\\% CI]", "$C$", "TFLOPs/ep.", "Easy / med. / hard", "Moves",
                       "Rejected \\%", "Val. recall", "Plan first ok \\%"], rows, "lrrrrrrrr")
    C.ablation(bars)
    for key, w in (("single_d3_Ebase", "SingleBase"), ("single_d3", "SingleSft"), ("single_d3_Erl", "SingleRl"),
                   ("team_P3E3V3_Pbase_Ebase_Vbase", "MixBase"), ("team_P3E3V3_Pbase_Esft_Vbase", "MixSft"),
                   ("team_P3E3V3_Pbase_Erl_Vbase", "MixRl"), ("team_P3E3V3", "AllSft")):
        a = AB[key]["all"]
        num(f"ab{w}", pct(a["success"]))
        num(f"abC{w}", f3(a["C_compute"]))
        num(f"abF{w}", f"{a['flops_total_T']:.0f}")
        if a.get("val_n"):
            num(f"abRej{w}", pct(a["val_reject_rate"], 0))
            num(f"abRetry{w}", pct(a["retry_rate"], 0))
        if a.get("plan_first_ok") is not None:
            num(f"abPlan{w}", pct(a["plan_first_ok"], 0))

    # plan following (every team condition with a planner)
    rows = []
    for key, lab, kind in CAPPED:
        if kind == "single":
            continue
        pf = plan_following(D.team_rows(key))
        rows.append([lab + " (budget $B$)", pf["n"], pct(pf["follow"], 0), pct(pf["follow_ok"], 0), pct(pf["off"], 0), pct(pf["off_ok"], 0)])
    for key, lab, col in ABL:
        if key.startswith("single"):
            continue
        pf = plan_following(D.team_rows(key, "test_n100_ablation"))
        rows.append([lab + " (no cap)", pf["n"], pct(pf["follow"], 0), pct(pf["follow_ok"], 0), pct(pf["off"], 0), pct(pf["off_ok"], 0)])
        w = {"team_P3E3V3_Pbase_Ebase_Vbase": "MixBase", "team_P3E3V3_Pbase_Esft_Vbase": "MixSft",
             "team_P3E3V3_Pbase_Erl_Vbase": "MixRl", "team_P3E3V3": "AllSft"}[key]
        num(f"follow{w}", pct(pf["follow"], 0))
        num(f"followOk{w}", pct(pf["follow_ok"], 0))
        num(f"offOk{w}", pct(pf["off_ok"], 0))
    table("plan_following", ["Condition", "Moves", "Plays the plan's move \\%", "...optimal \\%", "Plays off plan \\%", "...optimal \\%"],
          rows, "lrrrrr")
    num("singleMoveOkSft", pct(sum(c for r in D.team_rows("single_d3", "test_n100_ablation") for c in r["correct"]) /
                               max(1, sum(len(r["correct"]) for r in D.team_rows("single_d3", "test_n100_ablation"))), 0))

    # ------------------------------------------------------------------ diagrams + qualitative
    K.protocol_diagram()
    T = {k: D.team_rows(k) for k, *_ in CAPPED}
    A = {k: D.team_rows(k, "test_n100_ablation") for k, *_ in ABL}
    ids = [r["instance_id"] for r in T["single_d3"]]
    for k, v in list(T.items()) + list(A.items()):
        if [r["instance_id"] for r in v] != ids:
            raise SystemExit(f"{k} not aligned")
    n = len(ids)
    ex: Dict[str, str] = {}
    i1 = next(i for i in range(n) if T["single_d3"][i]["solved"] and not T["team_P3E1V3"][i]["solved"] and T["single_d3"][i]["difficulty"] == "easy")
    K.team_film("svg_q1_team_vs_single", f"Team P3/E1/V3 vs single agent d=3 ({ids[i1]})",
                "Rule: first easy test board solved by the single agent at d=3 and failed by the team P3/E1/V3 (SFT backbone, budget B).",
                [("Single agent, d=3", T["single_d3"][i1]), ("Team P3/E1/V3", T["team_P3E1V3"][i1])])
    ex["q1"] = ids[i1]

    def wrong_reject(r):
        vs = r["validator"] or []
        for a_, b_ in zip(vs, vs[1:]):
            if a_["env_turn"] == b_["env_turn"] and a_["verdict"] == "REJECT" and a_["correct"] and not b_["correct"]:
                return True
        return False

    i2 = next(i for i in range(n) if wrong_reject(A["team_P3E3V3"][i]))
    K.team_film("svg_q2_reject_good_move", f"The validator rejects a correct move ({ids[i2]})",
                "Rule: first test board where the all-SFT team (P3/E3/V3) rejects an optimal proposal and the retry is not optimal.",
                [("Team all SFT, P3/E3/V3", A["team_P3E3V3"][i2]), ("Single agent SFT, d=3", A["single_d3"][i2])])
    ex["q2"] = ids[i2]
    i3 = next(i for i in range(n) if A["single_d3"][i]["solved"] and A["single_d3"][i]["difficulty"] == "medium")
    K.team_film("svg_q3_backbones", f"One board, three executors with a base-model planner and validator ({ids[i3]})",
                "Rule: first medium test board solved by the single SFT agent at d=3. All roles at d=3, no budget cap.",
                [("P,V base + E base", A["team_P3E3V3_Pbase_Ebase_Vbase"][i3]), ("P,V base + E SFT", A["team_P3E3V3_Pbase_Esft_Vbase"][i3]),
                 ("P,V base + E RL", A["team_P3E3V3_Pbase_Erl_Vbase"][i3])], maxf=7)
    ex["q3"] = ids[i3]
    # counts for the text
    wr = sum(1 for r in A["team_P3E3V3"] if wrong_reject(r))
    num("wrongRejectEps", wr)
    good_rej = sum(1 for r in A["team_P3E3V3"] for v in (r["validator"] or []) if v["correct"] and v["verdict"] == "REJECT")
    good_all = sum(1 for r in A["team_P3E3V3"] for v in (r["validator"] or []) if v["correct"])
    num("goodRejectedAllSft", pct(good_rej / max(1, good_all), 0))
    (D.REPORT / "tables" / "examples.json").write_text(json.dumps(ex, indent=2))

    # prompts (verbatim, first test board)
    from alc.multiagent import roles as R
    from alc.sokoban.env import SokobanTask

    t = SokobanTask(strict_seeds=False)
    t.reset(200000, "easy")
    out = []
    for lab, ctx in (("PLANNER", R.planner_context(t.obs, t.actions_left())),
                     ("EXECUTOR (with a plan and a rejection)", R.executor_context(t.context(), ["Down", "Right"], ["Up"])),
                     ("VALIDATOR", R.validator_context(t.obs, t.actions_left(), "Down"))):
        out.append(f"===== {lab} =====")
        for m in ctx.messages:
            out.append(f"[{m['role']}]")
            out += m["content"].splitlines()
        out.append(f"[assistant] {ctx.prefill}" + (" -> scored continuations: APPROVE</answer> | REJECT</answer>" if lab == "VALIDATOR" else ""))
        out.append("")
    # the typewriter font has no "√" (box on target): printed as "v/" (noted above the listing)
    import textwrap

    wrapped = [w for ln in out for w in (textwrap.wrap(ln, 105, subsequent_indent="    ", break_long_words=False) or [""])]
    (D.REPORT / "tables" / "prompts.txt").write_text("\n".join(wrapped).replace("√", "v/") + "\n", encoding="utf-8")  # long lines wrapped

    lines = ["% generated by analysis/rq4_report/make_all.py; do not edit"] + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(NUM.items())]
    (D.REPORT / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(NUM)} numbers, tables and figures written to {D.REPORT}")


if __name__ == "__main__":
    main()
