"""Hand-coded SVG figures (training step, loops, boards, before/after episodes) -> svg + pdf + png via rsvg-convert.

Boards are rebuilt from the logged seed and actions (:func:`data.replay`), never drawn by hand. Example boards are picked by a
fixed rule: the *first* board in validation order that falls in the category (see :func:`first_board`).
"""

from __future__ import annotations

import os
import subprocess
from html import escape
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import data as D

RSVG = os.environ.get("RSVG_CONVERT", "/home/achowd10/miniconda3/envs/alc_svg/bin/rsvg-convert")
INK, MUTED, LINE = "#1d1d1b", "#6b6a66", "#c9c7c0"
GOOD, WARN, BAD, NONE = "#0b7d4f", "#b26a00", "#c4322f", "#8a8984"
COL = {"ouro_sft": "#104281", "ouro_grpo": "#EB6834", "ouro_rltt": "#1BAF7A", "qwen_sft": "#A9A8A2", "qwen_grpo": "#52514E"}
FONT = "DejaVu Sans"
WALL = 0
DELTA = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}


def text(x, y, s, size=9, fill=INK, anchor="start", weight="normal", style="") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {style}>{escape(str(s))}</text>')


def rect(x, y, w, h, fill="none", stroke="none", sw=1.0, rx=0.0, extra="") -> str:
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>'


def line(x1, y1, x2, y2, c=MUTED, w=1.2, marker="", extra="") -> str:
    m = f'marker-end="url(#{marker})"' if marker else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}" {m} {extra}/>'


def arrow_def(id_: str, c: str) -> str:
    return (f'<marker id="{id_}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')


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


# ------------------------------------------------------------------ tiles
def tile_wall(x, y, t) -> str:
    return rect(x, y, t, t, "#8d877e") + rect(x + t * .06, y + t * .08, t * .88, t * .36, "#a49d93", rx=t * .05) + \
        rect(x + t * .06, y + t * .54, t * .40, t * .38, "#a49d93", rx=t * .05) + rect(x + t * .54, y + t * .54, t * .40, t * .38, "#a49d93", rx=t * .05)


def tile_target(x, y, t) -> str:
    c = f'cx="{x + t / 2:.2f}" cy="{y + t / 2:.2f}"'
    return f'<circle {c} r="{t * .27:.2f}" fill="none" stroke="#c4322f" stroke-width="{t * .09:.2f}"/><circle {c} r="{t * .09:.2f}" fill="#c4322f"/>'


def tile_box(x, y, t, on) -> str:
    f, s = ("#58a56f", "#2c6b42") if on else ("#d6a256", "#8a5b1c")
    a, b = t * .13, t * .87
    return rect(x + a, y + a, b - a, b - a, f, s, t * .07, t * .06) + \
        f'<path d="M{x + t * .26:.2f},{y + t * .26:.2f} L{x + t * .74:.2f},{y + t * .74:.2f} M{x + t * .74:.2f},{y + t * .26:.2f} L{x + t * .26:.2f},{y + t * .74:.2f}" stroke="{s}" stroke-width="{t * .07:.2f}" fill="none"/>'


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
    if info["dist_before"] is not None and info["dist_after"] is None:
        return "dead"
    if not info["valid"] or not info["action_is_effective"]:
        return "none"
    return "good" if info["correct"] else "bad"


KIND_COL = {"good": GOOD, "bad": WARN, "none": NONE, "dead": BAD}


# ------------------------------------------------------------------ film strips
def collapse(infos: Sequence[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """(first turn, count) of runs of the same ineffective action, so that a stuck model needs one frame."""
    out: List[Tuple[int, int]] = []
    for i, inf in enumerate(infos):
        if out:
            j, n = out[-1]
            if move_kind(inf) == "none" and move_kind(infos[j]) == "none" and inf["action"] == infos[j]["action"]:
                out[-1] = (j, n + 1)
                continue
        out.append((i, 1))
    return out


def pick_frames(g: Sequence[Tuple[int, int]], kinds: Sequence[str], maxf: int) -> List[int]:
    """Indices into ``g`` to draw: the first frames, and always the move that causes a deadlock."""
    if len(g) <= maxf:
        return list(range(len(g)))
    dead = next((j for j, (i, _) in enumerate(g) if kinds[i] == "dead"), None)
    return list(range(maxf)) if dead is None or dead < maxf else list(range(maxf - 1)) + [dead]


def outcome_text(rec, rp) -> Tuple[str, str]:
    if rp["success"]:
        n, o = len(rp["infos"]), rec["optimal_len"]
        return f"SOLVED in {n} moves" + (" (shortest possible)" if n == o else f" (shortest: {o})"), GOOD
    why = {"deadlock": "deadlock: a box is stuck for good", "repeat": "keeps repeating one move", "cycle": "walks in circles",
           "out_of_moves": "ran out of moves"}[D.failure_kind(rec, rp["states"])]
    return f"FAILED after {len(rp['infos'])} moves: {why}", BAD


def strip(model: str, rec: Dict[str, Any], x: float, y: float, t: float, maxf: int) -> Tuple[str, float, float]:
    """One row: the model's episode on one board. Returns (svg, width, height)."""
    rp = D.replay(rec["seed"], rec["difficulty"], rec["actions"])
    if rp["success"] != rec["success"]:
        raise ValueError(f"replay of {rec['instance_id']} does not reproduce the logged outcome")
    g = collapse(rp["infos"])
    sel = pick_frames(g, [move_kind(i) for i in rp["infos"]], maxf)
    bw, gap = rp["fixed"].shape[1] * t, 7.0
    bh = rp["fixed"].shape[0] * t
    o = [rect(x, y + 2, 4, 11, COL[model]), text(x + 9, y + 11, D.NAME[model], 10, weight="bold")]
    msg, c = outcome_text(rec, rp)
    o.append(text(x + 88, y + 11, msg, 9, c, weight="bold"))
    fx, fy = x, y + 20
    prev = -1
    for j in sel:
        skipped = sum(n for _, n in g[prev + 1:j])
        if skipped:
            o.append(text(fx + 13, fy + bh / 2 + 1, f"+{skipped}", 9, MUTED, "middle", "bold") + text(fx + 13, fy + bh / 2 + 11, "more", 7, MUTED, "middle"))
            fx += 32
        prev = j
        i, n = g[j]
        inf = rp["infos"][i]
        k = move_kind(inf)
        o.append(board(rp["fixed"], rp["states"][i], rp["targets"], fx, fy, t))
        if inf["action"] in DELTA:
            dr, dc = DELTA[inf["action"]]
            r, cc = rp["states"][i].player
            cx, cy = fx + (cc + .5) * t, fy + (r + .5) * t
            o.append(line(cx, cy, cx + dc * t * 1.12, cy + dr * t * 1.12, KIND_COL[k], t * .17, "a" + k))
        o.append(rect(fx, fy, bw, bh, "none", KIND_COL[k], 1.5))
        mark = {"good": "✓", "bad": "•", "none": "×", "dead": "! deadlock"}[k]
        o.append(text(fx + bw / 2, fy + bh + 10, f"{inf['action'] or 'invalid'} {mark}" + (f" ({n} times)" if n > 1 else ""), 7.2, KIND_COL[k], "middle"))
        fx += bw + gap
    left = sum(n for _, n in g[prev + 1:])
    if left:
        o.append(text(fx + 13, fy + bh / 2 + 1, f"+{left}", 9, MUTED, "middle", "bold") + text(fx + 13, fy + bh / 2 + 11, "more", 7, MUTED, "middle"))
        fx += 32
    o.append(board(rp["fixed"], rp["states"][-1], rp["targets"], fx, fy, t))
    o.append(rect(fx - 1, fy - 1, bw + 2, bh + 2, "none", c, 2.4))
    o.append(text(fx + bw / 2, fy + bh + 10, "end", 7.2, c, "middle", "bold"))
    return "".join(o), fx + bw - x, bh + 36


def film(stem: str, title: str, recs: Dict[str, Dict[str, Any]], t: float = 9.0, maxf: int = 10) -> None:
    body, y, w = [], 44.0, 0.0
    any_rec = next(iter(recs.values()))
    body.append(text(10, 17, title, 11, weight="bold"))
    body.append(text(10, 31, f"Validation board {any_rec['instance_id']}: shortest solution {any_rec['optimal_len']} moves, limit {any_rec['max_turns']}. Greedy play.", 8.5, MUTED))
    for m, r in recs.items():
        s, sw, sh = strip(m, r, 10, y, t, maxf)
        body.append(s)
        y += sh + 8
        w = max(w, sw)
    lx = 10
    for k in KIND_COL:
        body.append(rect(lx, y, 9, 9, "none", KIND_COL[k], 1.8) + text(lx + 14, y + 8, {"good": "✓ optimal move", "bad": "• legal, not optimal", "none": "× no effect (blocked)", "dead": "! move that makes the board unsolvable"}[k], 8, MUTED))
        lx += {"good": 105, "bad": 130, "none": 135, "dead": 0}[k]
    defs = "".join(arrow_def("a" + k, c) for k, c in KIND_COL.items())
    write(stem, svg(max(w + 20, 610), y + 18, "".join(body), defs))


# ------------------------------------------------------------------ paths
def path_panel(model: str, rec, x, y, t) -> Tuple[str, float, float]:
    rp = D.replay(rec["seed"], rec["difficulty"], rec["actions"])
    w, h = rp["fixed"].shape[1] * t, rp["fixed"].shape[0] * t
    o = [board(rp["fixed"], rp["states"][-1], rp["targets"], x, y, t)]
    pts = [s.player for s in rp["states"]]
    n = len(pts)
    off = [((i * 37) % 7 - 3) * t * .045 for i in range(n)]  # small fixed offsets keep revisited cells readable
    xy = [(x + (c + .5) * t + off[i], y + (r + .5) * t + off[i]) for i, (r, c) in enumerate(pts)]
    o.append('<polyline points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in xy) + f'" fill="none" stroke="{COL[model]}" stroke-width="{t * .10:.1f}" stroke-linejoin="round" opacity="0.85"/>')
    o.append(f'<circle cx="{xy[0][0]:.1f}" cy="{xy[0][1]:.1f}" r="{t * .13:.1f}" fill="#ffffff" stroke="{COL[model]}" stroke-width="{t * .07:.1f}"/>')
    for b in rp["states"][0].boxes - rp["states"][-1].boxes:  # ghost of the box's start cell
        o.append(rect(x + b[1] * t + t * .13, y + b[0] * t + t * .13, t * .74, t * .74, "none", "#8a5b1c", t * .05, t * .06, 'stroke-dasharray="2.5,2"'))
    msg, c = outcome_text(rec, rp)
    o.append(rect(x - 1, y - 1, w + 2, h + 2, "none", c, 2.2))
    o.append(rect(x, y - 15, 4, 10, COL[model]) + text(x + 8, y - 6, D.NAME[model], 9, weight="bold"))
    head, _, tail = msg.partition(":") if msg.startswith("FAILED") else msg.partition(" (")
    o.append(text(x, y + h + 12, head, 7.6, c, weight="bold"))
    if tail:
        o.append(text(x, y + h + 22, tail.strip(" )") if msg.startswith("FAILED") else "(" + tail, 7.2, MUTED))
    return "".join(o), w, h


def paths(stem: str, title: str, rows: List[Tuple[str, Dict[str, Dict[str, Any]]]], size: float = 118.0) -> None:
    body = [text(10, 17, title, 11, weight="bold"),
            text(10, 31, "Line: player path (white dot = start). Dashed square: where a box started. Frame: green solved, red failed.", 8.2, MUTED)]
    y, W = 62.0, 0.0
    for lab, recs in rows:
        body.append(text(10, y - 4, lab, 8.5, MUTED))
        x, hmax = 10.0, 0.0
        for m, r in recs.items():
            n = {"easy": 6, "medium": 7, "hard": 8}[r["difficulty"]]
            s, w, h = path_panel(m, r, x, y + 20, size / n)
            body.append(s)
            x += w + 42
            hmax = max(hmax, h)
        W = max(W, x)
        y += hmax + 62
    write(stem, svg(max(W, 500), y - 14, "".join(body)))


# ------------------------------------------------------------------ outcome map
MAP = {(True, True): ("#8fc7a8", "solved before and after"), (False, True): ("#0b7d4f", "newly solved"),
       (True, False): ("#c4322f", "newly failed"), (False, False): ("#e6e4de", "failed before and after")}


def outcome_map(T: Dict[str, List[Dict[str, Any]]], stem: str = "svg_outcome_map") -> None:
    body = [text(10, 17, "Every validation board, before vs. after training (one square = one board)", 11, weight="bold")]
    x0, cell = 10.0, 10.5
    for pi, (m, b) in enumerate(D.BEFORE.items()):
        x = x0 + pi * 218
        body.append(rect(x, 30, 4, 11, COL[m]) + text(x + 9, 39, f"{D.NAME[b]}  →  {D.NAME[m]}", 9.5, weight="bold"))
        y = 52.0
        for df in D.DIFFS:
            recs = [(p, q) for p, q in zip(T[b], T[m]) if p["difficulty"] == df]
            won = sum(q["success"] and not p["success"] for p, q in recs)
            lost = sum(p["success"] and not q["success"] for p, q in recs)
            body.append(text(x, y + 6, f"{df}: {sum(p['success'] for p, _ in recs)} → {sum(q['success'] for _, q in recs)}   (+{won} / −{lost})", 8, MUTED))
            for i, (p, q) in enumerate(recs):
                fill = MAP[(p["success"], q["success"])][0]
                cx, cy = x + (i % 20) * cell * .97, y + 11 + (i // 20) * cell
                body.append(rect(cx, cy, cell - 1.6, cell - 1.6, fill, rx=1.2))
                if (p["success"], q["success"]) == (True, False):
                    body.append(line(cx + 1.5, cy + 1.5, cx + cell - 3.1, cy + cell - 3.1, "#ffffff", 1.2))
                elif (p["success"], q["success"]) == (False, True):
                    body.append(line(cx + (cell - 1.6) / 2, cy + 1.6, cx + (cell - 1.6) / 2, cy + cell - 3.2, "#ffffff", 1.2) + line(cx + 1.6, cy + (cell - 1.6) / 2, cx + cell - 3.2, cy + (cell - 1.6) / 2, "#ffffff", 1.2))
            y += 11 + 5 * cell + 9
    lx = 10
    for c, lab in MAP.values():
        body.append(rect(lx, y + 4, 9, 9, c, rx=1.2) + text(lx + 14, y + 12, lab, 8, MUTED))
        lx += 22 + len(lab) * 5.4
    write(stem, svg(660, y + 22, "".join(body)))


# ------------------------------------------------------------------ diagrams
def box(x, y, w, h, head, lines, fill="#f6f5f1", stroke="#9b9a95") -> str:
    return rect(x, y, w, h, fill, stroke, 1.1, 5) + text(x + w / 2, y + 17, head, 9.5, weight="bold", anchor="middle") + \
        "".join(text(x + w / 2, y + 32 + 12 * i, l, 8, "#3c3b38", "middle") for i, l in enumerate(lines))


def pipeline() -> None:
    w, h, g = 190, 76, 34
    X = [10 + i * (w + g) for i in range(3)]
    b = [text(10, 18, "One training step (repeated 50 times; the same for all three runs)", 11, weight="bold")]
    b.append(box(X[0], 34, w, h, "1. Pick 16 boards", ["from the current curriculum phase", "(same boards in all three runs)"]))
    b.append(box(X[1], 34, w, h, "2. Play each board 8 times", ["128 episodes, sampled at T = 1", "Ouro: 4 loops, exit gate off"]))
    b.append(box(X[2], 34, w, h, "3. Score each episode", ["solved +1, box ±0.1,", "move −0.01, invalid −0.1"]))
    b.append(box(X[2], 160, w, h, "4. Compare within a board", ["advantage A = (R − mean) / std", "drop boards with 8 equal rewards"]))
    b.append(box(X[1], 160, w, h, "5. Loss on action tokens", ["GRPO: loop 4 only", "RLTT: loops 1-4, weighted", "+ 0.02 · KL to the SFT model"], "#fdeadf", "#EB6834"))
    b.append(box(X[0], 160, w, h, "6. One AdamW update", ["of the new LoRA adapter (r = 16)", "lr 1e-5; batch is then discarded"]))
    for i in (0, 1):
        b.append(line(X[i] + w, 72, X[i + 1] - 3, 72, MUTED, 1.6, "ar"))
        b.append(line(X[2 - i], 198, X[1 - i] + w + 3, 198, MUTED, 1.6, "ar"))
    b.append(line(X[2] + w / 2, 110, X[2] + w / 2, 157, MUTED, 1.6, "ar"))
    b.append(line(X[0] + w / 2, 160, X[0] + w / 2, 113, MUTED, 1.6, "ar"))
    b.append(text(X[0] + w / 2 + 8, 139, "next step", 8, MUTED))
    b.append(text(10, 262, "Every 10 steps: greedy play on 300 fixed validation boards + checkpoint. The orange box is the only difference between GRPO and RLTT.", 8.5, MUTED))
    write("svg_training_step", svg(658, 274, "".join(b), arrow_def("ar", MUTED)))


def loops_diagram(weights: Sequence[float], grads: Sequence[float]) -> None:
    b = [text(10, 18, "Where the loss is applied in Ouro (one shared 24-layer block, used 4 times)", 11, weight="bold")]

    def panel(y0, title, color, w, note):
        o = [rect(10, y0 + 2, 5, 13, color), text(21, y0 + 13, title, 10.5, weight="bold"), text(21, y0 + 27, note, 8.3, MUTED)]
        for k in range(4):
            x = 92 + k * 135
            o.append(rect(x, y0 + 48, 86, 36, "#e4edf8", "#256ABF", 1.2, 5) + text(x + 43, y0 + 64, f"Block, loop {k + 1}", 8.8, weight="bold", anchor="middle") + text(x + 43, y0 + 77, "shared weights + LoRA", 6.6, MUTED, "middle"))
            o.append(line(x - (48 if k else 40), y0 + 66, x - 3, y0 + 66, MUTED, 1.5, "ar"))
            on = w[k] > 0
            c = color if on else "#c9c7c0"
            o.append(line(x + 43, y0 + 84, x + 43, y0 + 103, c, 1.6, "" if not on else "", "" if on else 'stroke-dasharray="3,3"'))
            o.append(rect(x + 9, y0 + 104, 68, 21, "#ffffff", c, 1.3, 4, "" if on else 'stroke-dasharray="3,3"') + text(x + 43, y0 + 118, "norm + LM head", 7, INK if on else "#9b9a95", "middle"))
            if on:
                o.append(text(x + 43, y0 + 139, f"loss weight {100 * w[k]:.0f}%", 8.2, INK, "middle", "bold"))
            else:
                o.append(text(x + 43, y0 + 139, "no loss", 8, "#9b9a95", "middle"))
        o.append(text(50, y0 + 63, "board", 8.5, INK, "end") + text(50, y0 + 74, "+ history", 8.5, INK, "end"))
        return "".join(o)

    b.append(panel(34, "GRPO", COL["ouro_grpo"], [0, 0, 0, 1], "Policy-gradient loss on loop 4 only. Earlier loops learn indirectly, because the gradient flows back through them."))
    y = 196
    b.append(panel(y, "RLTT (exit-PDF weights)", COL["ouro_rltt"], weights, "The same loss and the same advantage at every loop. Weights come from Ouro's frozen exit gate. KL on loop 4 only."))
    b.append(text(21, y + 162, "Measured share of the gradient per loop (mean of 10 probes over training):", 8.5, weight="bold"))
    for k in range(4):
        x = 92 + k * 135
        b.append(rect(x, y + 172, 86, 11, "#eeece6", rx=2) + rect(x, y + 172, max(1.0, 86 * grads[k]), 11, COL["ouro_rltt"], rx=2))
        b.append(text(x + 43, y + 196, f"{100 * grads[k]:.1f}%", 9, INK, "middle", "bold"))
    write("svg_grpo_vs_rltt_loops", svg(640, y + 206, "".join(b), arrow_def("ar", MUTED)))


def legend_board(rec: Dict[str, Any]) -> None:
    rp = D.replay(rec["seed"], rec["difficulty"], rec["actions"])
    t = 25.0
    f, s0 = rp["fixed"], rp["states"][0]
    b = [text(10, 18, "The task: push every box X onto a target O. One move per turn.", 11, weight="bold"),
         text(10, 33, f"Validation board {rec['instance_id']} (shortest solution {rec['optimal_len']} moves, at most {rec['max_turns']} turns)", 8.5, MUTED)]
    b.append(text(10, 54, "What the model sees (text)", 9, weight="bold"))
    for r in range(f.shape[0]):
        row = ""
        for c in range(f.shape[1]):
            p = (r, c)
            row += ("#" if f[r, c] == WALL else "√" if p in s0.boxes and p in rp["targets"] else "X" if p in s0.boxes else
                    "S" if p == s0.player and p in rp["targets"] else "P" if p == s0.player else "O" if p in rp["targets"] else "_")
        for c, ch in enumerate(row):
            b.append(f'<text x="{24 + c * 16:.0f}" y="{82 + r * 21:.0f}" font-family="DejaVu Sans Mono" font-size="14" fill="{INK}" text-anchor="middle">{escape(ch)}</text>')
    b.append(text(172, 54, "The same board, drawn", 9, weight="bold"))
    b.append(board(f, s0, rp["targets"], 172, 64, t))
    x, y = 345.0, 64.0
    items = [(lambda a, c: tile_wall(a, c, 18), "wall"), (lambda a, c: rect(a, c, 18, 18, "#f7f3ea", "#e8e2d3", .5) + tile_target(a, c, 18), "target (O)"),
             (lambda a, c: rect(a, c, 18, 18, "#f7f3ea", "#e8e2d3", .5) + tile_box(a, c, 18, False), "box (X)"),
             (lambda a, c: rect(a, c, 18, 18, "#f7f3ea", "#e8e2d3", .5) + tile_box(a, c, 18, True), "box on target (√)"),
             (lambda a, c: rect(a, c, 18, 18, "#f7f3ea", "#e8e2d3", .5) + tile_player(a, c, 18), "player (P)")]
    b.append(text(x, 54, "Legend", 9, weight="bold"))
    for i, (fn, lab) in enumerate(items):
        b.append(fn(x, y + i * 26) + text(x + 25, y + i * 26 + 13, lab, 8.5))
    b.append(text(468, 54, "Reward of an episode", 9, weight="bold"))
    for i, (a, c) in enumerate((("solved", "+1.0"), ("box onto a target", "+0.1"), ("box off a target", "−0.1"), ("each valid move", "−0.01"), ("invalid answer", "−0.1"))):
        b.append(text(468, 78 + i * 22, a, 8.8) + text(622, 78 + i * 22, c, 8.8, anchor="end", weight="bold") + line(468, 83 + i * 22, 622, 83 + i * 22, LINE, .6))
    write("svg_board_explained", svg(636, 64 + f.shape[0] * t + 12, "".join(b)))


# ------------------------------------------------------------------ selection rule
def first_board(T: Dict[str, List[Dict[str, Any]]], cond: Callable[[Dict[str, Dict[str, Any]]], bool], models: Sequence[str],
                skip: Sequence[str] = ()) -> Optional[Dict[str, Dict[str, Any]]]:
    """First val board (val order: easy, medium, hard; seeds ascending) whose records satisfy ``cond``."""
    for i in range(len(T[models[0]])):
        rs = {m: T[m][i] for m in models}
        if len({r["instance_id"] for r in rs.values()}) != 1:
            raise ValueError("val trajectories are not aligned")
        if rs[models[0]]["instance_id"] not in skip and cond(rs):
            return rs
    return None
