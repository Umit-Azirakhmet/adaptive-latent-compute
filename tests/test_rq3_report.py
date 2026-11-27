"""RQ3 report code: statistics helpers, SVG kit, chart saving, number registry (no model, CPU)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rq3_depth_controller/analysis/rq3_report"))

import rq3data as D  # noqa: E402
import rq3svg as K  # noqa: E402


def _make_all():
    """Load make_all.py under a unique name (RQ2's report also has a module called make_all)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("rq3_make_all", ROOT / "experiments/rq3_depth_controller/analysis/rq3_report/make_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wilson_and_mcnemar():
    lo, hi = D.wilson(30, 100)
    assert lo < 0.3 < hi and 0.2 < lo and hi < 0.4
    assert D.wilson(0, 0) == (0.0, 0.0)
    w, l, p = D.mcnemar([True, True, False, False], [False, False, False, True])
    assert (w, l) == (2, 1) and 0 < p <= 1
    assert D.mcnemar([True], [True])[2] == 1.0


def test_move_kind_and_collapse():
    good = {"dist_before": 3, "dist_after": 2, "valid": True, "action_is_effective": True, "correct": True, "action": "Up"}
    none = {"dist_before": 3, "dist_after": 3, "valid": True, "action_is_effective": False, "correct": False, "action": "Up"}
    dead = {"dist_before": 3, "dist_after": None, "valid": True, "action_is_effective": True, "correct": False, "action": "Up"}
    assert [K.move_kind(x) for x in (good, none, dead)] == ["good", "none", "dead"]
    assert K.collapse_runs([good, none, none, none, good], [3, 1, 1, 2, 2]) == [(0, 1), (1, 2), (3, 1), (4, 1)]


def test_svg_write_makes_vector_pdf(tmp_path, monkeypatch):
    if not Path(K.RSVG).exists():
        pytest.skip("rsvg-convert not available")
    monkeypatch.setattr(D, "REPORT", tmp_path)
    K.write("t", K.svg(100, 50, K.text(5, 20, "λ=0.2 ✓") + K.rect(5, 25, 20, 10, "#ff0000")))
    pdf = (tmp_path / "figures/t.pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and (tmp_path / "figures/t.png").exists() and (tmp_path / "figures/t.svg").exists()


def test_chart_save_outputs(tmp_path, monkeypatch):
    import rq3charts as C

    monkeypatch.setattr(D, "REPORT", tmp_path)
    C.collapse_mechanism([(0, 0.07, 0.5), (1, 0.01, 0.1)], stem="c")
    assert all((tmp_path / f"figures/c.{e}").exists() for e in ("svg", "pdf", "png"))


def test_number_registry_rules():
    M = _make_all()

    M.NUM.clear()
    M.num("abc", 1)
    with pytest.raises(ValueError):
        M.num("abc", 2)
    with pytest.raises(ValueError):
        M.num("a1", 2)
    assert M.tex("RL λ=0.2 (none→4)") == r"RL $\lambda$=0.2 (none$\to$4)"
    M.NUM.clear()


def test_replay_reproduces_a_logged_episode():
    try:
        rows = D.episodes("fixed_d3")
    except FileNotFoundError:
        pytest.skip("test episodes not on this machine")
    r = rows[0]
    rp = D.replay(r["seed"], r["difficulty"], r["actions"])
    assert rp["success"] == r["solved"] and len(rp["infos"]) == r["turns"]
