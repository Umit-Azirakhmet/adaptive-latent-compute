#!/usr/bin/env python3
"""Uncertainty-rule cutpoints tuned on the val ``tune`` instances to hit several compute levels (spec §5).

    python .../tune_uncertainty.py --env sokoban [--targets 1.5 2 2.5 3 3.5] [--signal entropy]

For each target mean depth m, the depth mix is the two adjacent depths with mean m (e.g. 2.5 → half d2, half d3),
and the cutpoints are the entropy quantiles giving that mix on the tune states (higher entropy → deeper).
Writes ``results/uncertainty_rules_<env>.json`` (a list usable as ``uncertainty:<json>`` in eval_policies.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

RESULTS = ROOT / "experiments/rq3_depth_controller/results"


def tune_rules(scores: np.ndarray, cad: np.ndarray, targets: List[float], signal: str, env: str) -> List[dict]:
    from alc.controller.baselines import fit_cutpoints, mix_for_mean_depth

    rules = []
    for m in targets:
        cut = fit_cutpoints(scores, mix_for_mean_depth(m))
        d = 1 + (scores[:, None] > np.array(cut)[None, :]).sum(1)
        rules.append({"name": f"unc_{signal}_m{m:g}", "cutpoints": cut, "signal": signal, "target_mean_depth": m,
                      "tune_mean_depth": float(d.mean()), "tune_accuracy": float(cad[np.arange(len(d)), d - 1].mean()),
                      "env": env, "n_tune": int(len(d))})
    return rules


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, choices=["sokoban", "nestful"])
    ap.add_argument("--labels", default=str(RESULTS / "oracle_labels_val.jsonl"))
    ap.add_argument("--features", default="val_v1")
    ap.add_argument("--targets", nargs="+", type=float, default=[1.5, 2.0, 2.5, 3.0, 3.5])
    ap.add_argument("--signal", default="entropy", choices=["entropy", "neg_maxprob"])
    a = ap.parse_args(argv)
    from alc.controller.baselines import load_labels
    from alc.controller.cache import FeatureCache
    from eval_policies import out_root

    labels = [l for l in load_labels(Path(a.labels)).values() if l["env"] == a.env and l.get("val_role") == "tune"]
    if not labels:
        raise SystemExit("no tune-split val labels (test labels are never used for tuning)")
    cache = FeatureCache(out_root() / "features" / a.features).load()
    rows = FeatureCache(Path(".")).rows(cache, [l["state_hash"] for l in labels])
    f = cache["features"]
    scores = f.entropy[rows] if a.signal == "entropy" else -f.maxprob[rows]
    cad = np.array([l["correct_at_depth"] for l in labels], bool)
    rules = tune_rules(scores, cad, a.targets, a.signal, a.env)
    out = RESULTS / f"uncertainty_rules_{a.env}.json"
    out.write_text(json.dumps(rules, indent=2) + "\n")
    for r in rules:
        print(f"{r['name']}: cut {np.round(r['cutpoints'], 3).tolist()}  depth {r['tune_mean_depth']:.2f}  "
              f"tune acc {r['tune_accuracy']:.3f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
