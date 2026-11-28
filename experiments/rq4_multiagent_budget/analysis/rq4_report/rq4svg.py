"""RQ4 SVG figures: team protocol diagram and team-episode film strips. Board tiles and the SVG→PDF/PNG writer are the
RQ3 report's (``rq3svg``), pointed at the RQ4 report folder."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import rq4data as D

sys.path.insert(0, str(D.ROOT / "experiments/rq3_depth_controller/analysis/rq3_report"))
import rq3svg as K  # noqa: E402

K.D = D  # write() and replay() use the RQ4 report folder
text, rect, line, svg, write, box, board = K.text, K.rect, K.line, K.svg, K.write, K.box, K.board
INK, MUTED, GOOD, BAD, WARN, NONE, DEPTH = K.INK, K.MUTED, K.GOOD, K.BAD, K.WARN, K.NONE, K.DEPTH
ROLE_COL = {"planner": "#1BAF7A", "executor": "#EB6834", "validator": "#9b59b6", "single": "#52514E"}


def protocol_diagram() -> None:
    b = [text(10, 18, "One environment step of the team (one frozen backbone per role; each role turn has its own depth)", 11, weight="bold")]
    b.append(box(10, 40, 170, 92, "Planner (if needed)", ["sees: current board", "says: next ≤3 moves", "'<answer>R || R || U</answer>'",
                                                          "at step 1, every 3 moves,"], "#e8f6ef", ROLE_COL["planner"]))
    b.append(text(95, 141, "after a rejection, off-plan", 8, "#3c3b38", "middle"))
    b.append(box(220, 40, 170, 92, "Executor", ["sees: single-agent prompt", "+ history + plan line", "+ rejected moves", "says: one move"],
                 "#fdeadf", ROLE_COL["executor"]))
    b.append(box(430, 40, 170, 92, "Validator", ["sees: board + proposed move", "forced choice:", "log p(APPROVE) vs", "log p(REJECT)"],
                 "#f1e8f6", ROLE_COL["validator"]))
    b.append(box(640, 40, 130, 92, "Environment", ["executes the move", "reward, checker", "next board"]))
    for x1, x2 in ((180, 217), (390, 427), (600, 637)):
        b.append(line(x1, 86, x2, 86, MUTED, 1.5, "ar"))
    b.append(text(612, 80, "APPROVE", 7.5, GOOD, "middle", "bold"))
    b.append(f'<path d="M515,132 C515,175 305,175 305,135" fill="none" stroke="{BAD}" stroke-width="1.5" marker-end="url(#ab)"/>')
    b.append(text(410, 172, "REJECT → retry with the rejection noted (≤ 2 retries, then executed anyway)", 8, BAD, "middle"))
    b.append(text(10, 205, "Shared budget: b ← b − d·n after every role turn (n = generated tokens; validator: verdict tokens). B = median cost of the", 8.5, MUTED))
    b.append(text(10, 219, "all-d=2 team on val. Once b ≤ 0 every role runs at d = 1 (soft cap). C_compute and FLOPs count every role turn.", 8.5, MUTED))
    write("svg_team_protocol", svg(780, 230, "".join(b), K.arrow_def("ar", MUTED) + K.arrow_def("ab", BAD)))


def team_strip(label: str, rec: Dict[str, Any], x: float, y: float, t: float, maxf: int) -> Tuple[str, float, float]:
    """One team episode: a frame per executed move with role depths, plan, proposals and verdicts."""
    rp = D.replay(rec["seed"], rec["difficulty"], rec["actions"])
    if rp["success"] != rec["solved"]:
        raise ValueError(f"replay of {rec['instance_id']} does not reproduce the logged outcome")
    by_turn: Dict[int, List[Dict[str, Any]]] = {}
    for rt in rec["role_turns"]:
        by_turn.setdefault(rt["env_turn"], []).append(rt)
    vals: Dict[int, List[Dict[str, Any]]] = {}
    for v in rec["validator"] or []:
        vals.setdefault(v["env_turn"], []).append(v)
    plans = {p["env_turn"]: p for p in (rec["plans"] or [])}
    bw, bh, gap = rp["fixed"].shape[1] * t, rp["fixed"].shape[0] * t, 10.0
    fw = max(bw, 86)
    o = [rect(x, y + 2, 4, 11, MUTED), text(x + 9, y + 11, label, 9.5, weight="bold")]
    ok = rp["success"]
    o.append(text(x + 9, y + 24, ("SOLVED" if ok else "FAILED") + f" after {len(rp['infos'])} moves · C_compute {rec['C_compute']:.2f} · "
                  f"{len(rec['role_turns'])} role turns, {rec['retries']} retries", 8.2, GOOD if ok else BAD))
    fx, fy = x, y + 34
    n = min(len(rp["infos"]), maxf)
    for i in range(n):
        rts = by_turn.get(i, [])
        dep = " ".join(f"{rt['role'][0].upper()}{rt['depth']}" for rt in rts)
        o.append(text(fx + fw / 2, fy + 8, f"t{i}: {dep}", 7, INK, "middle", "bold"))
        o.append(board(rp["fixed"], rp["states"][i], rp["targets"], fx + (fw - bw) / 2, fy + 12, t))
        inf = rp["infos"][i]
        k = K.move_kind(inf)
        if inf.get("action") in K.DELTA:
            dr, dc = K.DELTA[inf["action"]]
            r, cc = rp["states"][i].player
            cx, cy = fx + (fw - bw) / 2 + (cc + .5) * t, fy + 12 + (r + .5) * t
            o.append(line(cx, cy, cx + dc * t * 1.12, cy + dr * t * 1.12, K.KIND_COL[k], t * .17, "a" + k))
        o.append(rect(fx + (fw - bw) / 2, fy + 12, bw, bh, "none", K.KIND_COL[k], 1.6))
        ly = fy + bh + 22
        if i in plans:
            pl = plans[i]["plan"]
            o.append(text(fx + fw / 2, ly, "plan: " + (" ".join(m[0] for m in pl) if pl else "(none)"), 6.8, ROLE_COL["planner"], "middle"))
            ly += 9
        for v in vals.get(i, []):
            mark = "✓" if v["correct"] else ("!" if v["deadlock"] else "•")
            o.append(text(fx + fw / 2, ly, f"{v['move']}{mark} → {v['verdict'][:3]}", 6.8,
                          GOOD if (v["verdict"] == "APPROVE") == v["correct"] else BAD, "middle"))
            ly += 9
        o.append(text(fx + fw / 2, ly, f"played {inf.get('action') or 'invalid'} {K.KIND_MARK[k]}", 7, K.KIND_COL[k], "middle", "bold"))
        fx += fw + gap
    if len(rp["infos"]) > n:
        o.append(text(fx + 14, fy + 12 + bh / 2, f"+{len(rp['infos']) - n}", 9, MUTED, "middle", "bold"))
        fx += 32
    o.append(text(fx + bw / 2, fy + 8, "end", 7.2, GOOD if ok else BAD, "middle", "bold"))
    o.append(board(rp["fixed"], rp["states"][-1], rp["targets"], fx, fy + 12, t))
    o.append(rect(fx - 1, fy + 11, bw + 2, bh + 2, "none", GOOD if ok else BAD, 2.4))
    return "".join(o), fx + bw - x, bh + 96


def team_film(stem: str, title: str, subtitle: str, rows: List[Tuple[str, Dict[str, Any]]], t: float = 9.0, maxf: int = 8) -> None:
    body, y, w = [text(10, 17, title, 11, weight="bold"), text(10, 31, subtitle, 8.3, MUTED)], 44.0, 0.0
    for lab, rec in rows:
        s, sw, sh = team_strip(lab, rec, 10, y, t, maxf)
        body.append(s)
        y += sh
        w = max(w, sw)
    body.append(text(10, y + 6, "Header: depth of each role turn at that move (P planner, E executor attempts, V validator checks, S single agent).", 7.8, MUTED))
    body.append(text(10, y + 18, "Proposals: ✓ optimal, • not optimal, ! deadlock; verdict green = agrees with the solver, red = disagrees.", 7.8, MUTED))
    defs = "".join(K.arrow_def("a" + k, c) for k, c in K.KIND_COL.items())
    write(stem, svg(max(w + 20, 700), y + 30, "".join(body), defs))
