#!/usr/bin/env python3
"""RQ1 tables (RQ1_depth_sweep.md §9 stems).

    python experiments/rq1_depth_sweep/analysis/make_tables.py

Writes ``report/tables/rq1_*.tex`` and CSV mirrors under ``results/``.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RES = HERE.parent / "results"
TAB = HERE.parent / "report" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))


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
        return f"{x:.{nd}g}" if abs(x) >= 1e4 or (0 < abs(x) < 1e-3) else f"{x:.{nd}f}".rstrip("0").rstrip(".")
    return str(x)


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def table_eval_sets() -> List[Dict[str, Any]]:
    rows_in = _read_csv(RES / "rq1_eval_sets.csv")
    counts: Dict[tuple, int] = defaultdict(int)
    for r in rows_in:
        counts[(r["env"], r["difficulty"])] += 1
    rows = []
    for (env, diff), n in sorted(counts.items()):
        rows.append([esc(env), esc(diff), str(n), "test"])
    if not rows:
        rows = [["--", "--", "0", "test"]]
    write_table("rq1_eval_sets", ["Env", "Difficulty", "n", "Split"], rows, "llrl")
    # CSV mirror
    out = RES / "rq1_eval_sets_summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["env", "difficulty", "n", "split"])
        for (env, diff), n in sorted(counts.items()):
            w.writerow([env, diff, n, "test"])
    return rows_in


def table_episode_results() -> List[Dict[str, Any]]:
    data = _read_csv(RES / "episode_summary.csv")
    rows = []
    for r in data:
        if r.get("metric_family") == "nestful_official":
            continue
        ci = ""
        if r.get("success_ci95_lo") not in (None, "") and r.get("success_ci95_hi") not in (None, ""):
            try:
                ci = f" [{pct(float(r['success_ci95_lo']))}, {pct(float(r['success_ci95_hi']))}]"
            except ValueError:
                ci = ""
        sr = pct(float(r["success_rate"])) if r.get("success_rate") not in (None, "") else "--"
        rows.append([
            esc(r.get("condition", "")), esc(r.get("env", "")), esc(r.get("difficulty", "")),
            r.get("n_episodes", ""), f"{sr}{ci}",
            pct(float(r["valid_format_rate"])) if r.get("valid_format_rate") not in (None, "") else "--",
            fmt(float(r["mean_C_compute"]), 3) if r.get("mean_C_compute") not in (None, "") else "--",
            fmt(float(r["mean_flops"]) / 1e12, 2) if r.get("mean_flops") not in (None, "") else "--",
        ])
    write_table("rq1_episode_results",
                ["Condition", "Env", "Diff", "n", r"Success \% [95\% CI]", r"Valid \%", r"$C_{\mathrm{compute}}$", "TFLOPs"],
                rows or [["--"] * 8], "lllrlrrr")
    # Official NESTful separate
    off = [r for r in data if r.get("metric_family") == "nestful_official"]
    orows = [[esc(r.get("condition", "")), r.get("n_episodes", ""),
              pct(float(r["success_rate"])) if r.get("success_rate") not in (None, "") else "--",
              pct(float(r["valid_format_rate"])) if r.get("valid_format_rate") not in (None, "") else "--"]
             for r in off]
    write_table("rq1_official_nestful", ["Condition", "n", r"Win/EM \%", r"Parse \%"],
                orows or [["--", "0", "--", "--"]], "lrrr")
    return data


def table_turn_type_accuracy() -> List[Dict[str, Any]]:
    data = _read_csv(RES / "turn_type_summary.csv")
    # Pivot: env × turn_type × condition
    by: Dict[tuple, Dict[str, str]] = defaultdict(dict)
    ns: Dict[tuple, str] = {}
    for r in data:
        key = (r["env"], r["turn_type"])
        by[key][r["condition"]] = pct(float(r["accuracy"])) if r.get("accuracy") not in (None, "") else "--"
        ns[key] = r.get("n", "")
    conds = ["ouro_d1", "ouro_d2", "ouro_d3", "ouro_d4", "qwen"]
    rows = []
    for (env, tt), cmap in sorted(by.items()):
        rows.append([esc(env), esc(tt), str(ns.get((env, tt), "")),
                     *[cmap.get(c, "--") for c in conds]])
    write_table("rq1_turn_type_accuracy",
                ["Env", "Turn type", "n", "d=1", "d=2", "d=3", "d=4", "Qwen"],
                rows or [["--"] * 8], "llrrrrrr")
    return data


def table_nonmonotonic() -> None:
    p = RES / "rq1_nonmonotonic.csv"
    data = _read_csv(p)
    rows = [[esc(r.get("scope", "")), esc(r.get("key", "")), r.get("count", ""),
             fmt(float(r["rate"]), 3) if r.get("rate") not in (None, "") else "--"] for r in data]
    write_table("rq1_nonmonotonic", ["Scope", "Key", "Count", "Rate"],
                rows or [["--", "--", "0", "--"]], "llrr")


def table_deviations() -> None:
    p = RES / "deviations.yaml"
    if not p.exists():
        return
    import yaml
    rows = [[esc(d["planned"]), esc(d["done"]), esc(d["why"])] for d in yaml.safe_load(p.read_text())]
    write_table("rq1_deviations", ["Planned", "Done", "Why"], rows, "p{4.2cm}p{4.6cm}p{6cm}")


def load_episode_summary() -> List[Dict[str, Any]]:
    return _read_csv(RES / "episode_summary.csv")


def load_turn_type_summary() -> List[Dict[str, Any]]:
    return _read_csv(RES / "turn_type_summary.csv")


def load_oracle_labels() -> List[Dict[str, Any]]:
    p = RES / "oracle_labels_v1.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def load_gate_summary() -> List[Dict[str, Any]]:
    return _read_csv(RES / "gate_summary.csv")


def main() -> None:
    table_eval_sets()
    table_episode_results()
    table_turn_type_accuracy()
    table_nonmonotonic()
    table_deviations()
    print("tables written to", TAB)


if __name__ == "__main__":
    main()
