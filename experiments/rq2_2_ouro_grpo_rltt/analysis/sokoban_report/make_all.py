#!/usr/bin/env python3
"""Build every figure, table and number of the RQ2.1 + RQ2.2 Sokoban report (CPU only, from logged runs).

    python experiments/rq2_2_ouro_grpo_rltt/analysis/sokoban_report/make_all.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boards as B  # noqa: E402
import charts as C  # noqa: E402
import data as D  # noqa: E402

M = C.MODELS
NUM = {}
RUN_ORDER = ("qwen_grpo", "ouro_grpo", "ouro_rltt")


def num(name: str, value) -> None:
    if not name.isalpha():
        raise ValueError(name)
    NUM[name] = str(value)


def pct(x, d=1) -> str:
    return f"{100 * x:.{d}f}"


def sgn(x, d=1) -> str:
    return f"{x:+.{d}f}".replace("-", "$-$")


def table(stem, head, rows, align=None) -> None:
    out = D.REPORT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    body = [f"\\begin{{tabular}}{{{align or 'l' + 'r' * (len(head) - 1)}}}", "\\toprule", " & ".join(head) + r" \\", "\\midrule"]
    for r in rows:
        body.append(r if isinstance(r, str) else " & ".join(str(x) for x in r) + r" \\")
    (out / f"{stem}.tex").write_text("\n".join(body + ["\\bottomrule", "\\end{tabular}", ""]), encoding="utf-8")


def pv(p) -> str:
    return "$<$0.001" if p < .001 else f"{p:.3f}"


def main() -> None:
    T = {m: D.trajectories(m) for m in M}
    ids = [[r["instance_id"] for r in T[m]] for m in M]
    assert all(i == ids[0] for i in ids) and len(ids[0]) == 300
    chk = json.loads((D.OUT / "rq2_2_ouro_grpo_rltt/val_trajectories/check.json").read_text())
    table("check", ["Model", "Solved in the replay", "Solved in the run log", "Same"],
          [[D.NAME[m], chk[m]["solved"], chk[m]["logged_solved"], "yes" if chk[m]["match"] else "\\textbf{no}"] for m in M])

    # ---------- replay states once
    kinds = {m: [D.failure_kind(r, D.replay(r["seed"], r["difficulty"], r["actions"])["states"]) or "solved" for r in T[m]] for m in M}
    F = {m: {df: Counter(k for k, r in zip(kinds[m], T[m]) if df == "all" or r["difficulty"] == df) for df in ("all",) + D.DIFFS} for m in M}
    Bh = {}
    for m in M:
        turns = [(e, v) for r in T[m] for e, v in zip(r["effective"], r["valid"])]
        sol = [r for r in T[m] if r["success"]]
        Bh[m] = {"ineffective": 100 * sum(not e for e, _ in turns) / len(turns), "echo": 100 * sum(D.is_echo(r["actions"]) for r in T[m]) / 300,
                 "deadlock": 100 * sum(r["dist"][-1] is None for r in T[m]) / 300,
                 "extra": sum(len(r["actions"]) - r["optimal_len"] for r in sol) / len(sol),
                 "acc": 100 * sum(sum(r["correct"]) for r in T[m]) / len(turns),
                 "best": 100 * sum(len(r["actions"]) == r["optimal_len"] for r in sol) / len(sol)}
    TT = {m: {k: (sum(c for r in T[m] for c, t in zip(r["correct"], r["turn_types"]) if t == k),
                  sum(t == k for r in T[m] for t in r["turn_types"])) for k in ("planning", "dependency", "routine", "recovery")} for m in M}

    # ---------- charts
    C.val_curves(); C.val_extra(); C.training_loss(); C.training_outcome(); C.stability(); C.success_by_difficulty_train()
    gm = C.group_mix()
    C.rltt_loops(); C.weight_vs_grad(); C.loop_readouts(); C.loop_readout_curves(); C.compute()
    pt = C.paired_train()
    C.bars_success(T); C.failures(F); C.behaviour(Bh); C.turn_types(TT); C.by_length(T)
    succ = {m: [r["success"] for r in T[m]] for m in M}
    echo = {m: [D.is_echo(r["actions"]) for r in T[m]] for m in M}
    P = {m: D.paired(succ[D.BEFORE[m]], succ[m]) for m in D.RUNS}
    C.won_lost({m: P[m] for m in RUN_ORDER})
    comps = [("Qwen: GRPO vs. SFT", "qwen_sft", "qwen_grpo"), ("Ouro: GRPO vs. SFT", "ouro_sft", "ouro_grpo"),
             ("Ouro: RLTT vs. SFT", "ouro_sft", "ouro_rltt"), ("Ouro: RLTT vs. GRPO", "ouro_grpo", "ouro_rltt")]
    for stem, vec, lab in (("forest_success", succ, "Change in validation success (points, paired 95% interval)"),
                           ("forest_echo", echo, "Change in episodes stuck repeating (points, paired 95% interval)")):
        C.forest([{"label": n, **D.paired(vec[a], vec[b]), "color": C.COL[b]} for n, a, b in comps], stem, lab)

    # ---------- tables
    rows = []
    for m in M:
        s = {df: [r["success"] for r in T[m] if df == "all" or r["difficulty"] == df] for df in ("all",) + D.DIFFS}
        lo, hi = D.wilson(sum(s["all"]), 300)
        rows.append([D.NAME[m], sum(s["all"]), pct(sum(s["all"]) / 300), f"{pct(lo)}--{pct(hi)}"] + [sum(s[d]) for d in D.DIFFS]
                    + [f"{sum(r['reward'] for r in T[m]) / 300:.3f}", f"{Bh[m]['acc']:.1f}", f"{Bh[m]['echo']:.1f}"])
    table("main_results", ["Model", "Solved", "Success \\%", "95\\% interval", "Easy", "Medium", "Hard", "Reward", "Optimal moves \\%", "Stuck \\%"], rows)
    rows = []
    for n, a, b in comps:
        for df in ("all",) + D.DIFFS:
            ix = [i for i, r in enumerate(T[a]) if df == "all" or r["difficulty"] == df]
            r = D.paired([succ[a][i] for i in ix], [succ[b][i] for i in ix])
            rows.append([n if df == "all" else "", df, f"{sum(succ[a][i] for i in ix)} $\\to$ {sum(succ[b][i] for i in ix)}", r["won"], r["lost"],
                         f"{sgn(100 * r['diff'])} $\\pm$ {100 * r['half']:.1f}", pv(r["p"])])
        if n != comps[-1][0]:
            rows.append("\\addlinespace")
    table("paired_success", ["Comparison", "Boards", "Solved", "Newly solved", "Newly failed", "Difference (points)", "McNemar $p$"], rows, "llrrrrr")
    rows = []
    for n, a, b in comps:
        r = D.paired(echo[a], echo[b])
        rows.append([n, f"{sum(echo[a])} $\\to$ {sum(echo[b])}", f"{sgn(100 * r['diff'])} $\\pm$ {100 * r['half']:.1f}", pv(r["p"])])
    table("paired_echo", ["Comparison", "Episodes stuck (of 300)", "Difference (points)", "McNemar $p$"], rows)
    V = {m: D.val(m) for m in D.RUNS}
    rows = []
    for i in range(6):
        rows.append([V["ouro_grpo"][i]["step"]] + [x for m in RUN_ORDER for x in (pct(V[m][i]["success_rate"]), pct(V[m][i]["echo_trap_rate"]), f"{V[m][i]['reward_mean']:.3f}")])
    table("val_by_step", ["Step"] + ["Success", "Stuck", "Reward"] * 3, rows, "r" + "rrr" * 3)
    p = (D.REPORT / "tables" / "val_by_step.tex")
    p.write_text(p.read_text().replace("\\toprule\n", "\\toprule\n & \\multicolumn{3}{c}{Qwen GRPO} & \\multicolumn{3}{c}{Ouro GRPO} & \\multicolumn{3}{c}{Ouro RLTT}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n"))
    rows = []
    for m in RUN_ORDER:
        t = D.train(m)
        for lo, hi, n in D.PHASES:
            s = t[lo - 1:hi]
            a = lambda f: sum(f(r) for r in s) / len(s)
            rows.append([D.NAME[m] if lo == 1 else "", f"{lo}--{hi}", f"{a(lambda r: r['update/pg_loss'] + D.BETA * r['update/kl']):.3f}", f"{a(lambda r: r['update/kl']):.4f}",
                         f"{a(lambda r: r['update/grad_norm']):.2f} / {max(r['update/grad_norm_max'] for r in s):.2f}", f"{a(lambda r: r['update/entropy']):.3f}",
                         pct(a(lambda r: r["train/success_rate"])), f"{a(lambda r: r['train/reward_mean']):.3f}", f"{a(lambda r: r['train/reward_var']):.3f}",
                         pct(a(lambda r: r["grpo/zero_var_frac"]), 0), f"{a(lambda r: r['train/turns_mean']):.1f}", f"{a(lambda r: r['step_s']) / 60:.1f}"])
        if m != RUN_ORDER[-1]:
            rows.append("\\addlinespace")
    table("train_phases", ["Run", "Steps", "Loss", "KL", "Grad norm mean / max", "Entropy", "Success \\%", "Reward", "Reward var.", "Dropped \\%", "Turns", "Min/step"], rows, "ll" + "r" * 10)
    rows = []
    for m in M:
        rows.append([D.NAME[m]] + [F[m]["all"][k] for k in ("solved",) + D.FAILURES] + [f"{Bh[m]['ineffective']:.1f}", f"{Bh[m]['extra']:.2f}", f"{Bh[m]['best']:.0f}"])
    table("failures", ["Model", "Solved", "Deadlock", "Repeats", "Circles", "Other", "No-effect moves \\%", "Extra moves if solved", "Shortest if solved \\%"], rows)
    table("turn_types", ["Model"] + [f"{k.capitalize()}" for k in ("planning", "dependency", "routine", "recovery")],
          [[D.NAME[m]] + [f"{100 * TT[m][k][0] / TT[m][k][1]:.1f} ({TT[m][k][1]})" for k in ("planning", "dependency", "routine", "recovery")] for m in M])
    rows = []
    for lab, r in (("Ouro SFT", V["ouro_grpo"][0]), ("Ouro GRPO", V["ouro_grpo"][-1]), ("Ouro RLTT", V["ouro_rltt"][-1])):
        rows.append([lab] + [pct(r[f"loop/acc_loop{k}"]) for k in (1, 2, 3, 4)] + [pct(r[f"loop/agree_loop{k}"]) for k in (1, 2, 3, 4)] + [f"{r[f'loop/logp_loop{k}']:.2f}".replace("-", "$-$") for k in (1, 2, 3, 4)])
    table("loops", ["Model"] + ["L1", "L2", "L3", "L4"] * 3, rows)
    p = D.REPORT / "tables" / "loops.tex"
    p.write_text(p.read_text().replace("\\toprule\n", "\\toprule\n & \\multicolumn{4}{c}{Readout move optimal (\\%)} & \\multicolumn{4}{c}{Agrees with played move (\\%)} & \\multicolumn{4}{c}{Log-prob of played tokens}\\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}\n"))
    probes = [r for r in D.train("ouro_rltt") if "update/gradfrac_loop1" in r]
    table("grad_share", ["Step"] + [f"Loop {k} share \\%" for k in (1, 2, 3, 4)] + ["Loop 4 cosine", "Probe tokens"],
          [[r["step"]] + [pct(r[f"update/gradfrac_loop{k}"]) for k in (1, 2, 3, 4)] + [f"{r['update/gradcos_loop4']:.3f}", int(r["update/probe_tokens"])] for r in probes])
    rows = []
    for m in RUN_ORDER:
        t = D.train(m)
        s = json.loads((D.RUNS[m] / "summary.json").read_text())
        vv = V[m]
        rows.append([D.NAME[m], s["gpu"].replace("NVIDIA ", ""), f"{s['wall_clock_h']:.1f}", f"{sum(r['step_s'] for r in t) / 60 / 50:.1f}", f"{sum(r['rollout_s'] for r in t) / 3600:.1f}",
                     f"{sum(r['update_s'] for r in t) / 3600:.1f}", f"{sum(x['val_time_s'] + x.get('loop/readout_s', 0) for x in vv) / 3600:.1f}",
                     f"{max(r['gpu_mem_peak_gb'] for r in t):.1f}", f"{sum(r['update/n_tokens'] for r in t) / 1000:.0f}k", f"{vv[-1]['flops_mean'] / 1e12:.0f}"])
    table("compute", ["Run", "GPU", "Wall h", "Min/step", "Rollout h", "Update h", "Val. h", "Peak GB", "Action tokens", "TFLOPs/val. episode"], rows)
    rows = []
    for m in RUN_ORDER:
        for i, (lo, hi, _) in enumerate(D.PHASES):
            c = gm[m][i]
            n = sum(c.values())
            rows.append([D.NAME[m] if not i else "", f"{lo}--{hi}", n] + [f"{c.get(k, 0)} ({100 * c.get(k, 0) / n:.0f}\\%)" for k in ("mixed", "all_solved", "all_failed", "dropped")])
    table("group_mix", ["Run", "Steps", "Groups", "Mixed", "All solved, kept", "All failed, kept", "Dropped"], rows, "llrrrrr")
    rows = []
    for key, lab in (("success", "Success"), ("echo", "Stuck repeating")):
        rows.append([lab] + [f"{sgn(100 * pt[f'{key}_{i}'][0])} $\\pm$ {100 * pt[f'{key}_{i}'][1]:.1f}" for i in range(3)])
    table("paired_train", ["RLTT $-$ GRPO (points)", "Steps 1--15", "Steps 16--35", "Steps 36--50"], rows)

    # per-step training log, appendix
    for m in RUN_ORDER:
        table(f"steps_{m}", ["Step", "Phase", "Success \\%", "Reward", "PG loss", "KL", "Entropy", "Grad norm", "Dropped \\%", "Turns", "Min"],
              [[r["step"], r["phase"] + 1, pct(r["train/success_rate"]), f"{r['train/reward_mean']:.2f}", f"{r['update/pg_loss']:.3f}", f"{r['update/kl']:.4f}", f"{r['update/entropy']:.3f}",
                f"{r['update/grad_norm']:.2f}", pct(r["grpo/zero_var_frac"], 0), f"{r['train/turns_mean']:.1f}", f"{r['step_s'] / 60:.1f}"] for r in D.train(m)])

    # ---------- advantage of a single extra move (all-solved groups)
    g = defaultdict(list)
    for r in D.rollouts("ouro_grpo"):
        g[(r["step"], r["group_id"])].append(r)
    allsol = [rs for rs in g.values() if all(r["success"] for r in rs) and rs[0]["kept"]]
    num("allSolvedGroups", len(allsol))
    num("allSolvedMinAdv", f"{min(r['advantage'] for rs in allsol for r in rs):.2f}".replace("-", "$-$"))

    # ---------- SVG figures
    w = [sum(r[f"update/weight_probe_loop{k}"] for r in probes) / len(probes) for k in (1, 2, 3, 4)]
    gs = [sum(r[f"update/gradfrac_loop{k}"] for r in probes) / len(probes) for k in (1, 2, 3, 4)]
    B.pipeline(); B.loops_diagram(w, gs); B.legend_board(T["ouro_sft"][0]); B.outcome_map(T)
    O = ("ouro_sft", "ouro_grpo", "ouro_rltt")
    Q = ("qwen_sft", "qwen_grpo")
    solved = lambda rs, *want: tuple(r["success"] for r in rs.values()) == want
    films = [("svg_film_both_fix_easy", "Easy board: RL fixes a failure (GRPO and RLTT)", O, lambda rs: solved(rs, False, True, True), 9, 10),
             ("svg_film_both_fix_medium", "Medium board: RL fixes a failure (GRPO and RLTT)", O, lambda rs: solved(rs, False, True, True) and rs["ouro_sft"]["difficulty"] == "medium", 8, 10),
             ("svg_film_only_grpo", "Only GRPO solves it", O, lambda rs: solved(rs, False, True, False), 9, 10),
             ("svg_film_only_rltt", "Only RLTT solves it", O, lambda rs: solved(rs, False, False, True), 9, 10),
             ("svg_film_regression", "Regression: solved before RL, failed after (GRPO and RLTT)", O, lambda rs: solved(rs, True, False, False), 8, 10),
             ("svg_film_all_fail_hard", "Hard board: every Ouro model fails", O, lambda rs: solved(rs, False, False, False) and rs["ouro_sft"]["difficulty"] == "hard", 7.5, 9),
             ("svg_film_qwen_fix", "Qwen: RL fixes a failure", Q, lambda rs: solved(rs, False, True), 9, 10),
             ("svg_film_qwen_fix_medium", "Qwen, medium board: RL fixes a failure", Q, lambda rs: solved(rs, False, True) and rs["qwen_sft"]["difficulty"] == "medium", 8, 10),
             ("svg_film_qwen_regression", "Qwen regression: solved before RL, failed after", Q, lambda rs: solved(rs, True, False), 9, 10)]
    made = {}
    for stem, title, models, cond, t, mf in films:
        rs = B.first_board(T, cond, models)
        made[stem] = rs[models[0]]["instance_id"] if rs else None
        if rs:
            B.film(stem, title, rs, t, mf)
    count = lambda models, *want: sum(tuple(T[m][i]["success"] for m in models) == want for i in range(300))
    num("cntBothFix", count(O, False, True, True)); num("cntOnlyGrpo", count(O, False, True, False)); num("cntOnlyRltt", count(O, False, False, True))
    num("cntRegBoth", count(O, True, False, False)); num("cntRegGrpo", count(O, True, False, True)); num("cntRegRltt", count(O, True, True, False))
    num("cntAllFail", count(O, False, False, False)); num("cntAllSolve", count(O, True, True, True))
    rows = []
    for df in D.DIFFS:  # second example per difficulty, so paths and film strips show different boards where possible
        used = [v for v in made.values() if v]
        cond = lambda rs, df=df: rs["ouro_sft"]["difficulty"] == df and not rs["ouro_sft"]["success"] and rs["ouro_grpo"]["success"]
        rs = B.first_board(T, cond, M, skip=used) or B.first_board(T, cond, M)
        if rs:
            rows.append((f"{rs['ouro_sft']['instance_id']}  (first unused {df} board that Ouro SFT fails and Ouro GRPO solves; shortest {rs['ouro_sft']['optimal_len']})", rs))
    B.paths("svg_paths_before_after", "The same validation boards played by all five models", rows)
    (D.REPORT / "tables" / "examples.json").write_text(json.dumps({"films": made, "paths": [r[0] for r in rows]}, indent=1))

    # ---------- numbers
    for m, n in (("qwen_grpo", "qg"), ("ouro_grpo", "og"), ("ouro_rltt", "or")):
        b = D.BEFORE[m]
        num(n + "Before", pct(sum(succ[b]) / 300)); num(n + "After", pct(sum(succ[m]) / 300)); num(n + "Won", P[m]["won"]); num(n + "Lost", P[m]["lost"])
        num(n + "Diff", sgn(100 * P[m]["diff"])); num(n + "Half", f"{100 * P[m]['half']:.1f}"); num(n + "P", pv(P[m]["p"]))
        e = D.paired(echo[b], echo[m])
        num(n + "EchoDiff", sgn(100 * e["diff"])); num(n + "EchoHalf", f"{100 * e['half']:.1f}"); num(n + "EchoP", pv(e["p"]))
        num(n + "EchoBefore", pct(sum(echo[b]) / 300)); num(n + "EchoAfter", pct(sum(echo[m]) / 300))
        s = json.loads((D.RUNS[m] / "summary.json").read_text())
        num(n + "Hours", f"{s['wall_clock_h']:.1f}")
        t = D.train(m)
        num(n + "KLlate", f"{sum(r['update/kl'] for r in t[35:]) / 15:.3f}"); num(n + "EntLate", f"{sum(r['update/entropy'] for r in t[35:]) / 15:.3f}"); num(n + "EntEarly", f"{sum(r['update/entropy'] for r in t[:15]) / 15:.3f}")
        num(n + "GnMax", f"{max(r['update/grad_norm_max'] for r in t):.2f}")
        num(n + "KLshare", f"{100 * sum(D.BETA * r['update/kl'] for r in t[35:]) / sum(r['update/pg_loss'] + D.BETA * r['update/kl'] for r in t[35:]):.2f}")
    r = D.paired(succ["ouro_grpo"], succ["ouro_rltt"])
    num("rgWon", r["won"]); num("rgLost", r["lost"]); num("rgDiff", sgn(100 * r["diff"])); num("rgHalf", f"{100 * r['half']:.1f}"); num("rgP", pv(r["p"]))
    e = D.paired(echo["ouro_grpo"], echo["ouro_rltt"])
    num("rgEchoDiff", sgn(100 * e["diff"])); num("rgEchoHalf", f"{100 * e['half']:.1f}"); num("rgEchoP", pv(e["p"]))
    for k, n in zip((1, 2, 3, 4), ("One", "Two", "Three", "Four")):
        num("w" + n, f"{100 * w[k - 1]:.0f}"); num("g" + n, f"{100 * gs[k - 1]:.1f}")
    num("gFourMin", f"{100 * min(x['update/gradfrac_loop4'] for x in probes):.0f}"); num("gFourMax", f"{100 * max(x['update/gradfrac_loop4'] for x in probes):.0f}")
    num("cosFourMin", f"{min(x['update/gradcos_loop4'] for x in probes):.3f}")
    num("probeTokMin", int(min(x["update/probe_tokens"] for x in probes))); num("probeTokMax", int(max(x["update/probe_tokens"] for x in probes))); num("nProbes", len(probes))
    for key, n in (("success", "Succ"), ("echo", "Echo")):
        for i, ph in enumerate(("A", "B", "C")):
            num(f"pt{n}{ph}", sgn(100 * pt[f"{key}_{i}"][0])); num(f"pt{n}{ph}h", f"{100 * pt[f'{key}_{i}'][1]:.1f}")
    for m, n in (("qwen_sft", "qs"), ("qwen_grpo", "qg"), ("ouro_sft", "os"), ("ouro_grpo", "og"), ("ouro_rltt", "or")):
        num(n + "Dead", F[m]["all"]["deadlock"]); num(n + "Rep", F[m]["all"]["repeat"]); num(n + "Cyc", F[m]["all"]["cycle"]); num(n + "Oth", F[m]["all"]["out_of_moves"])
        num(n + "Ineff", f"{Bh[m]['ineffective']:.1f}"); num(n + "Extra", f"{Bh[m]['extra']:.2f}"); num(n + "Acc", f"{Bh[m]['acc']:.1f}"); num(n + "Best", f"{Bh[m]['best']:.0f}")
        for k in ("planning", "dependency", "routine", "recovery"):
            num(n + "T" + k[:4], f"{100 * TT[m][k][0] / TT[m][k][1]:.0f}")
    # ---------- where the "stuck" episodes are (validation), and how alike the two Ouro policies are
    rows = []
    for m, n in (("qwen_sft", "qs"), ("qwen_grpo", "qg"), ("ouro_sft", "os"), ("ouro_grpo", "og"), ("ouro_rltt", "or")):
        st = D.stuck_breakdown(T[m])
        rows.append([D.NAME[m], st["stuck"], st["deadlocked"], st["open"], st["solved"], st["n_dead"], f"{st['first_dead_median']:g}"])
        for k, v in (("StuckDead", st["deadlocked"]), ("StuckOpen", st["open"]), ("StuckSolved", st["solved"]), ("DeadTurn", f"{st['first_dead_median']:g}")):
            num(n + k, v)
    table("stuck", ["Model", "Stuck", "of which deadlocked", "still solvable", "solved anyway", "Deadlocked episodes", "Median turn of the fatal move"], rows)
    num("sameSeq", sum(a["actions"] == b["actions"] for a, b in zip(T["ouro_grpo"], T["ouro_rltt"])))
    num("sameOutcome", sum(a["success"] == b["success"] for a, b in zip(T["ouro_grpo"], T["ouro_rltt"])))
    num("sameSeqSftGrpo", sum(a["actions"] == b["actions"] for a, b in zip(T["ouro_sft"], T["ouro_grpo"])))
    num("sameSeqSftRltt", sum(a["actions"] == b["actions"] for a, b in zip(T["ouro_sft"], T["ouro_rltt"])))
    rows = []
    for n, b, a in (("qg", "qwen_sft", "qwen_grpo"), ("og", "ouro_sft", "ouro_grpo"), ("or", "ouro_sft", "ouro_rltt")):
        won, lost = D.flips(kinds[b], kinds[a])
        rows.append([f"{D.NAME[b]} $\\to$ {D.NAME[a]}", sum(won.values()), won.get("deadlock", 0), won.get("repeat", 0), won.get("cycle", 0) + won.get("out_of_moves", 0),
                     sum(lost.values()), lost.get("deadlock", 0), sum(lost.values()) - lost.get("deadlock", 0)])
        num(n + "WonDead", won.get("deadlock", 0)); num(n + "WonRep", won.get("repeat", 0)); num(n + "LostDead", lost.get("deadlock", 0))
    table("flips", ["Change", "Newly solved", "were deadlocked", "were repeating", "other before", "Newly failed", "now deadlocked", "other now"], rows)
    m = {"qwen_sft": kinds["qwen_sft"], "qwen_grpo": kinds["qwen_grpo"]}
    rep = Counter(a for b, a in zip(m["qwen_sft"], m["qwen_grpo"]) if b == "repeat")
    num("qRepSolved", rep["solved"]); num("qRepDead", rep["deadlock"]); num("qRepRep", rep["repeat"])
    (D.REPORT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in NUM.items()), encoding="utf-8")
    print(json.dumps({"films": made, "numbers": NUM}, indent=0))


if __name__ == "__main__":
    main()
