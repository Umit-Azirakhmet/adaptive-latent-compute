"""Hand-written SVG figures for the RQ3 report (diagrams, Sokoban boards, episode film strips) -> svg + pdf + png.

PDF and PNG are produced from the SVG with rsvg-convert (env ``alc_svg``), so the PDF is vector. Boards are rebuilt
from logged seeds and actions (:func:`data.replay`); nothing is drawn by hand. Visual style follows the RQ2 report.
"""

from __future__ import annotations

import os
import subprocess
from html import escape
from typing import Any, Dict, List, Optional, Sequence, Tuple

import rq3data as D

RSVG = os.environ.get("RSVG_CONVERT", "/home/achowd10/miniconda3/envs/alc_svg/bin/rsvg-convert")
INK, MUTED, LINE = "#1d1d1b", "#6b6a66", "#c9c7c0"
GOOD, WARN, BAD, NONE = "#0b7d4f", "#b26a00", "#c4322f", "#8a8984"
DEPTH = {1: "#86B6EF", 2: "#3987E5", 3: "#256ABF", 4: "#104281"}  # loop palette of the RQ2 report
FONT = "DejaVu Sans"
WALL = 0
DELTA = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}


def text(x, y, s, size=9, fill=INK, anchor="start", weight="normal", style="") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {style}>{escape(str(s))}</text>')


def rect(x, y, w, h, fill="none", stroke="none", sw=1.0, rx=0.0, extra="") -> str:
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" {extra}/>')


def line(x1, y1, x2, y2, c=MUTED, w=1.2, marker="", extra="") -> str:
    m = f'marker-end="url(#{marker})"' if marker else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}" {m} {extra}/>'


def arrow_def(id_: str, c: str) -> str:
    return (f'<marker id="{id_}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')


def svg(w: float, h: float, body: str, defs: str = "") -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" viewBox="0 0 {w:.0f} {h:.0f}">'
            f'<defs>{defs}</defs>{rect(0, 0, w, h, "#ffffff")}{body}</svg>')


def write(stem: str, s: str) -> None:
    out = D.REPORT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{stem}.svg"
    p.write_text(s, encoding="utf-8")
    subprocess.run([RSVG, "-f", "pdf", "-o", str(out / f"{stem}.pdf"), str(p)], check=True)
    subprocess.run([RSVG, "-f", "png", "-z", "2", "-o", str(out / f"{stem}.png"), str(p)], check=True)


def box(x, y, w, h, head, lines, fill="#f6f5f1", stroke="#9b9a95", hsize=9.5) -> str:
    return rect(x, y, w, h, fill, stroke, 1.1, 5) + text(x + w / 2, y + 17, head, hsize, weight="bold", anchor="middle") + \
        "".join(text(x + w / 2, y + 32 + 12 * i, l, 8, "#3c3b38", "middle") for i, l in enumerate(lines))


# ------------------------------------------------------------------ tiles (RQ2 style)
def tile_wall(x, y, t) -> str:
    return rect(x, y, t, t, "#8d877e") + rect(x + t * .06, y + t * .08, t * .88, t * .36, "#a49d93", rx=t * .05) + \
        rect(x + t * .06, y + t * .54, t * .40, t * .38, "#a49d93", rx=t * .05) + \
        rect(x + t * .54, y + t * .54, t * .40, t * .38, "#a49d93", rx=t * .05)


def tile_target(x, y, t) -> str:
    c = f'cx="{x + t / 2:.2f}" cy="{y + t / 2:.2f}"'
    return (f'<circle {c} r="{t * .27:.2f}" fill="none" stroke="#c4322f" stroke-width="{t * .09:.2f}"/>'
            f'<circle {c} r="{t * .09:.2f}" fill="#c4322f"/>')


def tile_box(x, y, t, on) -> str:
    f, s = ("#58a56f", "#2c6b42") if on else ("#d6a256", "#8a5b1c")
    a, b = t * .13, t * .87
    return rect(x + a, y + a, b - a, b - a, f, s, t * .07, t * .06) + \
        (f'<path d="M{x + t * .26:.2f},{y + t * .26:.2f} L{x + t * .74:.2f},{y + t * .74:.2f} M{x + t * .74:.2f},'
         f'{y + t * .26:.2f} L{x + t * .26:.2f},{y + t * .74:.2f}" stroke="{s}" stroke-width="{t * .07:.2f}" fill="none"/>')


def tile_player(x, y, t) -> str:
    cx, cy = x + t / 2, y + t / 2
    return (f'<circle cx="{cx:.2f}" cy="{cy - t * .14:.2f}" r="{t * .17:.2f}" fill="#2a5fb0"/>'
            f'<path d="M{cx - t * .30:.2f},{cy + t * .36:.2f} a{t * .30:.2f},{t * .32:.2f} 0 0 1 {t * .60:.2f},0 z" fill="#2a5fb0"/>')


def board(fixed, state, targets, x, y, t, player=True) -> str:
    o = []
    for r in range(fixed.shape[0]):
        for c in range(fixed.shape[1]):
            px, py = x + c * t, y + r * t
            if fixed[r, c] == WALL:
                o.append(tile_wall(px, py, t))
            else:
                o.append(rect(px, py, t, t, "#f7f3ea", "#e8e2d3", .4))
                if (r, c) in targets:
                    o.append(tile_target(px, py, t))
    for (r, c) in state.boxes:
        o.append(tile_box(x + c * t, y + r * t, t, (r, c) in targets))
    if player:
        r, c = state.player
        o.append(tile_player(x + c * t, y + r * t, t))
    return "".join(o)


def move_kind(info: Dict[str, Any]) -> str:
    if info.get("dist_before") is not None and info.get("dist_after") is None:
        return "dead"
    if not info.get("valid") or not info.get("action_is_effective"):
        return "none"
    return "good" if info.get("correct") else "bad"


KIND_COL = {"good": GOOD, "bad": WARN, "none": NONE, "dead": BAD}
KIND_MARK = {"good": "✓", "bad": "•", "none": "×", "dead": "!"}


# ------------------------------------------------------------------ diagrams
def pipeline_diagram() -> None:
    b = [text(10, 18, "RQ3 pipeline: from RQ1 states to one evaluation harness for every depth policy", 11, weight="bold")]
    W, H = 150, 78
    # column 1: data
    b.append(box(10, 36, W, H, "RQ1 test states", ["10,225 states (Eval B)", "labels v1: smallest correct d", "evaluation only"]))
    b.append(box(10, 128, W, H, "Val states + labels", ["Sokoban: batched, d = 1..4", "NESTful: sequential (RQ1)", "fit / early-stop / tune split"]))
    b.append(box(10, 220, W, H, "Train boards", ["Sokoban train seeds", "curriculum: easy, then", "easy + medium (no hard)"]))
    # column 2: features
    b.append(box(190, 82, W, H + 10, "Loop-1 features", ["one loop over the prompt", "mean-pool over the last", "user message (2048-d)", "cached by state hash"],
                 "#e4edf8", "#256ABF"))
    b.append(box(190, 220, W, H, "RL training", ["16 boards × 8 episodes", "R = R_task − λ·C_compute", "REINFORCE on depth only"], "#fdeadf", "#EB6834"))
    # column 3: policies
    pol = ["fixed d ∈ {1,2,3,4}", "exit gate t ∈ {.3,.5,.7,.9}", "uncertainty (loop-1 entropy)", "supervised MLP (val labels)",
           "RL controller (λ)", "oracle (checker, upper bound)"]
    b.append(rect(370, 36, 170, 262, "#f6f5f1", "#9b9a95", 1.1, 5) + text(455, 53, "Depth policies", 9.5, weight="bold", anchor="middle"))
    for i, p in enumerate(pol):
        b.append(rect(380, 64 + i * 38, 150, 28, "#ffffff", "#c9c7c0", 1, 4) + text(455, 82 + i * 38, p, 7.8, anchor="middle"))
    # column 4: harness
    b.append(box(570, 60, 170, 92, "State-level harness", ["CPU, cached test states", "per-turn accuracy vs C", "ρ with oracle depth,", "over/under-thinking"]))
    b.append(box(570, 180, 170, 104, "Episode-level harness", ["900 test boards (300/diff.)", "greedy backbone, batched", "success, C_compute, FLOPs", "depth by turn type / index"]))
    for (x1, y1, x2, y2) in ((160, 75, 187, 110), (160, 167, 187, 140), (160, 259, 187, 259), (340, 127, 377, 127),
                             (265, 220, 265, 185), (340, 259, 377, 222), (540, 106, 567, 106), (540, 232, 567, 232)):
        b.append(line(x1, y1, x2, y2, MUTED, 1.4, "ar"))
    b.append(text(10, 320, "Backbone for everything: ouro_sft (Ouro-1.4B + SFT LoRA), frozen, bf16. Only the 0.53M-parameter controller is trained.",
                  8.5, MUTED))
    write("svg_pipeline", svg(750, 330, "".join(b), arrow_def("ar", MUTED)))


def controller_diagram() -> None:
    b = [text(10, 18, "One turn with the depth controller (loop-1 reuse: the feature pass is loop 1 of the chosen depth)", 11, weight="bold")]
    y = 40
    b.append(box(10, y, 120, 70, "Context", ["system prompt + history", "+ current board (text)", "+ '<answer>' prefill"]))
    b.append(rect(160, y, 110, 70, "#e4edf8", "#256ABF", 1.2, 5) + text(215, y + 20, "Loop 1", 10, weight="bold", anchor="middle") +
             text(215, y + 36, "24 shared layers", 8, MUTED, "middle") + text(215, y + 50, "tokens 1..T−1", 8, MUTED, "middle") +
             text(215, y + 63, "cache slots 0..23", 7.5, "#256ABF", "middle"))
    b.append(box(300, y, 130, 70, "Pool + features", ["mean of loop-1 states over", "the last user message", "x = [LN(h̄), b, role]"]))
    b.append(rect(460, y, 120, 70, "#fdeadf", "#EB6834", 1.2, 5) + text(520, y + 20, "Controller π_φ", 10, weight="bold", anchor="middle") +
             text(520, y + 36, "2065 → 256 → 4", 8, MUTED, "middle") + text(520, y + 50, "argmax (eval)", 8, MUTED, "middle") +
             text(520, y + 63, "sample (training)", 8, MUTED, "middle"))
    for x1, x2 in ((130, 157), (270, 297), (430, 457)):
        b.append(line(x1, y + 35, x2, y + 35, MUTED, 1.5, "ar"))
    y2 = 150
    b.append(text(528, y + 92, "depth d ∈ {1, 2, 3, 4}", 9, "#EB6834", "start", "bold"))
    b.append(line(520, y + 72, 520, y2 - 3, "#EB6834", 1.5, "ao"))
    for k in range(2, 5):
        x = 160 + (k - 2) * 125
        b.append(rect(x, y2, 105, 56, "#ffffff", DEPTH[k], 1.5, 5, 'stroke-dasharray="4,3"') +
                 text(x + 52, y2 + 20, f"Loop {k}", 9.5, weight="bold", anchor="middle") +
                 text(x + 52, y2 + 35, f"only if d ≥ {k}", 8, MUTED, "middle") +
                 text(x + 52, y2 + 48, f"slots {24 * (k - 1)}..{24 * k - 1}", 7.5, DEPTH[k], "middle"))
    b.append(line(215, y + 72, 215, y2 - 3, "#256ABF", 1.5, "ab"))
    b.append(text(222, y + 96, "loop-1 states", 7.5, "#256ABF"))
    b.append(box(560, y2, 180, 56, "generate at depth d", ["last prompt token + decode", "(HF generate, cache reused)"]))
    b.append(line(535, y2 + 28, 557, y2 + 28, MUTED, 1.5, "ar"))
    b.append(box(560, y2 + 80, 180, 56, "Environment", ["parse '<answer>Up</answer>'", "step, checker, reward"]))
    b.append(line(650, y2 + 56, 650, y2 + 77, MUTED, 1.5, "ar"))
    b.append(text(10, y2 + 100, "Compute of the turn: prompt and generated tokens each pass d loops, so FLOPs = 2·P_block·d·(T + n) + 2·P_head·n.", 8.5, MUTED))
    b.append(text(10, y2 + 114, "Without reuse the feature pass would add 2·P_block·T (one more loop over the prompt) to every turn.", 8.5, MUTED))
    b.append(text(10, y2 + 128, "C_compute counts generated tokens only: Σ_t d_t n_t / (4 Σ_t n_t).", 8.5, MUTED))
    defs = arrow_def("ar", MUTED) + arrow_def("ao", "#EB6834") + arrow_def("ab", "#256ABF")
    write("svg_controller_turn", svg(750, y2 + 140, "".join(b), defs))


def training_diagram() -> None:
    w, h, g = 200, 82, 30
    X = [10 + i * (w + g) for i in range(3)]
    b = [text(10, 18, "One controller training step (50 steps per run; the Ouro backbone stays frozen)", 11, weight="bold")]
    b.append(box(X[0], 34, w, h, "1. Pick 16 train boards", ["curriculum: easy for the first 30%,", "then easy + medium (50/50)", "hard is never trained on"]))
    b.append(box(X[1], 34, w, h, "2. Play each board 8 times", ["128 greedy episodes; the 8 of a", "board differ only in the depths", "sampled from π_φ each turn"]))
    b.append(box(X[2], 34, w, h, "3. Score each episode", ["R = R_task − λ·C_compute", "R_task: solved +1, box ±0.1,", "move −0.01, invalid −0.1"]))
    b.append(box(X[2], 170, w, h, "4. Advantages", ["episode: A = (R − mean)/std in", "the board's group (8 runs);", "per-turn variants: see §4.5"], "#fdeadf", "#EB6834"))
    b.append(box(X[1], 170, w, h, "5. Loss on depth choices", ["−mean[A · Σ_t log π_φ(d_t|x_t)]", "− η·entropy (η: 0.01 → 0)", "log π recomputed from stored x_t"]))
    b.append(box(X[0], 170, w, h, "6. One Adam update of φ", ["lr 1e-4, grad clip 1.0", "every 10 steps: validation on", "96 val boards; keep best ckpt"]))
    for i in (0, 1):
        b.append(line(X[i] + w, 75, X[i + 1] - 3, 75, MUTED, 1.6, "ar"))
        b.append(line(X[2 - i], 211, X[1 - i] + w + 3, 211, MUTED, 1.6, "ar"))
    b.append(line(X[2] + w / 2, 116, X[2] + w / 2, 167, MUTED, 1.6, "ar"))
    b.append(line(X[0] + w / 2, 170, X[0] + w / 2, 119, MUTED, 1.6, "ar"))
    b.append(text(X[0] + w / 2 + 8, 147, "next step", 8, MUTED))
    write("svg_training_step", svg(X[2] + w + 10, 268, "".join(b), arrow_def("ar", MUTED)))


def legend_board(rec: Dict[str, Any]) -> None:
    rp = D.replay(rec["seed"], rec["difficulty"], rec["actions"])
    t = 25.0
    f, s0 = rp["fixed"], rp["states"][0]
    b = [text(10, 18, "The task: push every box onto a target, one move per turn", 11, weight="bold"),
         text(10, 33, f"Test board {rec['instance_id']} (shortest solution {rec['optimal_len']} moves, at most {rec['max_turns']} turns)", 8.5, MUTED)]
    b.append(text(10, 54, "What the model reads", 9, weight="bold"))
    for r in range(f.shape[0]):
        row = ""
        for c in range(f.shape[1]):
            p = (r, c)
            row += ("#" if f[r, c] == WALL else "√" if p in s0.boxes and p in rp["targets"] else "X" if p in s0.boxes else
                    "S" if p == s0.player and p in rp["targets"] else "P" if p == s0.player else "O" if p in rp["targets"] else "_")
        for c, ch in enumerate(row):
            b.append(f'<text x="{24 + c * 16:.0f}" y="{82 + r * 21:.0f}" font-family="DejaVu Sans Mono" font-size="14" fill="{INK}" '
                     f'text-anchor="middle">{escape(ch)}</text>')
    b.append(text(172, 54, "The same board, drawn", 9, weight="bold"))
    b.append(board(f, s0, rp["targets"], 172, 64, t))
    x, y = 345.0, 64.0
    items = [(lambda a, c: tile_wall(a, c, 18), "wall (#)"),
             (lambda a, c: rect(a, c, 18, 18, "#f7f3ea", "#e8e2d3", .5) + tile_target(a, c, 18), "target (O)"),
             (lambda a, c: rect(a, c, 18, 18, "#f7f3ea", "#e8e2d3", .5) + tile_box(a, c, 18, False), "box (X)"),
             (lambda a, c: rect(a, c, 18, 18, "#f7f3ea", "#e8e2d3", .5) + tile_box(a, c, 18, True), "box on target (√)"),
             (lambda a, c: rect(a, c, 18, 18, "#f7f3ea", "#e8e2d3", .5) + tile_player(a, c, 18), "player (P)")]
    b.append(text(x, 54, "Legend", 9, weight="bold"))
    for i, (fn, lab) in enumerate(items):
        b.append(fn(x, y + i * 26) + text(x + 25, y + i * 26 + 13, lab, 8.5))
    b.append(text(478, 54, "Depth colours in the episode figures", 9, weight="bold"))
    for k in range(1, 5):
        b.append(rect(478, 66 + (k - 1) * 24, 30, 16, DEPTH[k], rx=3) + text(493, 78 + (k - 1) * 24, f"d={k}", 8, "#ffffff", "middle", "bold") +
                 text(516, 78 + (k - 1) * 24, f"{k} loop{'s' if k > 1 else ''} of the 24-layer block", 8.2))
    write("svg_board_explained", svg(720, max(64 + f.shape[0] * t + 12, 170), "".join(b)))


# ------------------------------------------------------------------ film strips with depth
def collapse_runs(infos: Sequence[Dict[str, Any]], depths: Sequence[int]) -> List[Tuple[int, int]]:
    """(first turn, count) of runs of the same ineffective action at the same depth (one frame each)."""
    out: List[Tuple[int, int]] = []
    for i, inf in enumerate(infos):
        if out:
            j, n = out[-1]
            if (move_kind(inf) == "none" and move_kind(infos[j]) == "none" and inf.get("action") == infos[j].get("action")
                    and depths[i] == depths[j]):
                out[-1] = (j, n + 1)
                continue
        out.append((i, 1))
    return out


def strip(label: str, color: str, rec: Dict[str, Any], x: float, y: float, t: float, maxf: int) -> Tuple[str, float, float]:
    rp = D.replay(rec["seed"], rec["difficulty"], rec["actions"])
    if rp["success"] != rec["solved"]:
        raise ValueError(f"replay of {rec['instance_id']} does not reproduce the logged outcome")
    depths = list(rec["depths_per_turn"])[: len(rp["infos"])]
    g = collapse_runs(rp["infos"], depths)
    kinds = [move_kind(i) for i in rp["infos"]]
    if len(g) > maxf:
        dead = next((j for j, (i, _) in enumerate(g) if kinds[i] == "dead"), None)
        sel = list(range(maxf)) if dead is None or dead < maxf else list(range(maxf - 1)) + [dead]
    else:
        sel = list(range(len(g)))
    bw, bh, gap = rp["fixed"].shape[1] * t, rp["fixed"].shape[0] * t, 8.0
    md = sum(d * n for d, n in zip(depths, rec["gen_tokens_per_turn"])) / max(1, sum(rec["gen_tokens_per_turn"]))
    o = [rect(x, y + 2, 4, 11, color), text(x + 9, y + 11, label, 9.5, weight="bold")]
    if rp["success"]:
        n, opt = len(rp["infos"]), rec["optimal_len"]
        msg, c = f"SOLVED in {n} moves" + (" (shortest)" if n == opt else f" (shortest {opt})"), GOOD
    else:
        dead = any(k == "dead" for k in kinds)
        msg, c = f"FAILED after {len(rp['infos'])} moves" + (": a move made the board unsolvable" if dead else ""), BAD
    o.append(text(x + 9, y + 24, f"{msg}   ·   C_compute {rec['C_compute']:.2f} (token-weighted mean depth {md:.2f})", 8.2, c))
    fx, fy = x, y + 32
    prev = -1
    for j in sel:
        skipped = sum(n for _, n in g[prev + 1:j])
        if skipped:
            o.append(text(fx + 13, fy + 12 + bh / 2, f"+{skipped}", 9, MUTED, "middle", "bold") + text(fx + 13, fy + 22 + bh / 2, "more", 7, MUTED, "middle"))
            fx += 32
        prev = j
        i, n = g[j]
        inf, d, k = rp["infos"][i], depths[i], kinds[i]
        o.append(rect(fx, fy, bw, 11, DEPTH[d], rx=2) + text(fx + bw / 2, fy + 8.5, f"t{i}  d={d}", 7, "#ffffff", "middle", "bold"))
        o.append(board(rp["fixed"], rp["states"][i], rp["targets"], fx, fy + 12, t))
        if inf.get("action") in DELTA:
            dr, dc = DELTA[inf["action"]]
            r, cc = rp["states"][i].player
            cx, cy = fx + (cc + .5) * t, fy + 12 + (r + .5) * t
            o.append(line(cx, cy, cx + dc * t * 1.12, cy + dr * t * 1.12, KIND_COL[k], t * .17, "a" + k))
        o.append(rect(fx, fy + 12, bw, bh, "none", DEPTH[d], 1.8))
        tt = (inf.get("turn_type") or "")[:4]
        o.append(text(fx + bw / 2, fy + bh + 22, f"{inf.get('action') or 'invalid'} {KIND_MARK[k]}" + (f" ×{n}" if n > 1 else ""), 7.2, KIND_COL[k], "middle"))
        o.append(text(fx + bw / 2, fy + bh + 31, tt, 6.6, MUTED, "middle"))
        fx += bw + gap
    left = sum(n for _, n in g[prev + 1:])
    if left:
        o.append(text(fx + 13, fy + 12 + bh / 2, f"+{left}", 9, MUTED, "middle", "bold") + text(fx + 13, fy + 22 + bh / 2, "more", 7, MUTED, "middle"))
        fx += 32
    o.append(text(fx + bw / 2, fy + 8.5, "end", 7.2, c, "middle", "bold"))
    o.append(board(rp["fixed"], rp["states"][-1], rp["targets"], fx, fy + 12, t))
    o.append(rect(fx - 1, fy + 11, bw + 2, bh + 2, "none", c, 2.4))
    return "".join(o), fx + bw - x, bh + 70


def film(stem: str, title: str, subtitle: str, rows: List[Tuple[str, str, Dict[str, Any]]], t: float = 9.0, maxf: int = 11) -> None:
    body, y, w = [text(10, 17, title, 11, weight="bold"), text(10, 31, subtitle, 8.3, MUTED)], 44.0, 0.0
    for lab, col, rec in rows:
        s, sw, sh = strip(lab, col, rec, 10, y, t, maxf)
        body.append(s)
        y += sh
        w = max(w, sw)
    lx = 10
    for k in range(1, 5):
        body.append(rect(lx, y, 24, 11, DEPTH[k], rx=2) + text(lx + 12, y + 8.5, f"d={k}", 7, "#ffffff", "middle", "bold"))
        lx += 30
    lx += 10
    for k, lab in (("good", "✓ optimal move"), ("bad", "• legal, not optimal"), ("none", "× no effect"), ("dead", "! board becomes unsolvable")):
        body.append(text(lx, y + 9, lab, 8, KIND_COL[k]))
        lx += {"good": 82, "bad": 105, "none": 68, "dead": 0}[k]
    defs = "".join(arrow_def("a" + k, c) for k, c in KIND_COL.items())
    write(stem, svg(max(w + 20, 640), y + 22, "".join(body), defs))
