#!/usr/bin/env python3
"""RQ2.2 LaTeX tables → report/tables/<stem>.tex (bare booktabs tabulars; RQ2.2 §8, §10).

* rq22_main_comparison — Table A: test success at d=4, FLOPs/episode, episodes to 90% (empty cell = no run)
* rq22_stability       — Table B
* rq22_depth_after_rl  — Table C: success at d=1..4 for Ouro SFT / GRPO / RLTT
* rq22_compute_used    — GPU-hours etc. (reported separately; runs are matched on episodes)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_table import complete, group, interactive_cells, pool, pooled_by_depth, read_csv  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RES = STUDY / "results"
TAB = STUDY / "report" / "tables"
EXP = STUDY.parent
MODELS = ["Qwen SFT", "Qwen GRPO", "Ouro SFT", "Ouro GRPO", "Ouro RLTT"]
ENV_COL = {"sokoban": "Sokoban success", "nestful": "NESTful win rate"}
_ESC = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$"}


def cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        v = f"{v:.0f}" if v == int(v) and abs(v) < 1e7 else f"{v:.3g}"
    return "".join(_ESC.get(c, c) for c in str(v))


def to_latex(rows: List[Dict[str, Any]]) -> str:
    keys: List[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    lines = [r"\begin{tabular}{" + "l" * len(keys) + "}", r"\toprule", " & ".join(map(cell, keys)) + r" \\", r"\midrule"]
    lines += [" & ".join(cell(r.get(k)) for k in keys) + r" \\" for r in rows]
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def write(stem: str, rows: List[Dict[str, Any]]) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{stem}.tex").write_text(to_latex(rows))
    print("wrote", TAB / f"{stem}.tex")


def qwen_rows() -> List[Dict[str, Any]]:
    """Qwen test results: RQ2.1's eval (SFT = ``qwen``, GRPO = its checkpoints), else RQ1's Qwen SFT."""
    q = interactive_cells(read_csv(EXP / "rq2_1_qwen_grpo/results/eval/episode_summary.csv"))
    if not any(r["condition"] == "qwen" for r in q):
        q += [r for r in interactive_cells(read_csv(EXP / "rq1_depth_sweep/results/episode_summary.csv"))
              if r["condition"] == "qwen"]
    out = []
    for (cond, env), g in group(q, "condition", "env").items():
        sft = cond == "qwen"
        if (sft or (cond.startswith("rq21_qwen_grpo") and env in cond)) and complete(g):
            out.append({"model": "Qwen SFT" if sft else "Qwen GRPO", "env": env, **pool(g)})
    return out


def main_comparison() -> None:
    t = [r for r in pooled_by_depth(read_csv(RES / "depth_after_rl.csv"),
                                    read_csv(EXP / "rq1_depth_sweep/results/episode_summary.csv")) if r["depth"] == 4]
    t += qwen_rows()
    stab = read_csv(RES / "stability_summary.csv")
    qstab = read_csv(EXP / "rq2_1_qwen_grpo/results/stability_summary.csv")
    by_model = {"Ouro GRPO": [r for r in stab if r["method"] == "grpo"],
                "Ouro RLTT": [r for r in stab if r["method"] == "rltt"],
                "Qwen GRPO": [r for r in qstab if "pilot" not in str(r["run_id"])]}
    rows = []
    for m in MODELS:
        row: Dict[str, Any] = {"Model / method": m + (" (d=4)" if m.startswith("Ouro") else "")}
        for env, col in ENV_COL.items():
            c = next((r for r in t if r["model"] == m and r["env"] == env), None)
            row[col] = f"{c['success']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]" if c else None
            row[f"FLOPs/episode ({env})"] = (c or {}).get("mean_flops")
            s = next((r for r in by_model.get(m, []) if r["env"] == env and r["seed"] == 0), None)
            row[f"Episodes to 90% ({env})"] = (s or {}).get("episodes_to_90pct_final")
        rows.append(row)
    write("rq22_main_comparison", rows)


def depth_after_rl() -> None:
    t = pooled_by_depth(read_csv(RES / "depth_after_rl.csv"), read_csv(EXP / "rq1_depth_sweep/results/episode_summary.csv"))
    if not any(r["model"] != "Ouro SFT" for r in t):
        print("skip rq22_depth_after_rl: no post-RL sweep")
        return
    rows = []
    for (env, m), g in group(t, "env", "model").items():
        by = {r["depth"]: r for r in g}
        rows.append({"env": env, "model": m, **{f"d={d}": by[d]["success"] if d in by else None for d in (1, 2, 3, 4)}})
    write("rq22_depth_after_rl", rows)


def simple(stem: str, csv_name: str) -> None:
    rows = read_csv(RES / f"{csv_name}.csv")
    if not rows:
        print(f"skip {stem}: no {csv_name}.csv")
    else:
        write(stem, rows)


def main() -> None:
    main_comparison()
    simple("rq22_stability", "stability_summary")
    depth_after_rl()
    simple("rq22_compute_used", "compute_used")


if __name__ == "__main__":
    main()
