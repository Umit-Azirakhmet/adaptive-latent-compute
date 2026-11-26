#!/usr/bin/env python3
"""Supervised depth MLP on val-split labels (RQ3 spec §5, DECISIONS R4). CPU, seconds.

    python .../train_supervised.py --env sokoban [--none-mode as4|drop] [--features val_v1] [--seed 0]

Data: ``results/oracle_labels_val.jsonl`` (build_val_labels.py) joined with the cached val features. Trains on
``val_role == fit``, early-stops on ``fit_es``, and reports the prior-shift grid on ``tune``. Never reads test
labels. Writes ``results/supervised_<env>_<none_mode>.pt`` (+ ``_history.json``, ``_grid.csv``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

RESULTS = ROOT / "experiments/rq3_depth_controller/results"
BETAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]


def load_split(env: str, labels_path: Path, features: str):
    from alc.controller.baselines import load_labels
    from alc.controller.cache import FeatureCache
    from eval_policies import out_root

    labels = [l for l in load_labels(labels_path).values() if l["env"] == env]
    if not labels:
        raise SystemExit(f"no {env} labels in {labels_path}")
    if any(l.get("val_role") is None for l in labels):
        raise SystemExit("labels have no val_role: not a val label file (test labels are evaluation only)")
    cache = FeatureCache(out_root() / "features" / features).load()
    X = cache["features"].pooled[FeatureCache(Path(".")).rows(cache, [l["state_hash"] for l in labels])]
    return labels, X


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, choices=["sokoban", "nestful"])
    ap.add_argument("--labels", default=str(RESULTS / "oracle_labels_val.jsonl"))
    ap.add_argument("--features", default="val_v1")
    ap.add_argument("--none-mode", default="as4", choices=["as4", "drop"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--class-weight", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from alc.controller.policy import save_controller
    from alc.controller.supervised import penalty_grid, targets, train_supervised

    labels, X = load_split(a.env, Path(a.labels), a.features)
    role = np.array([l["val_role"] for l in labels])
    keep, y = targets(labels, a.none_mode)
    keep = np.array(keep)
    r_keep = role[keep]
    tr, es = keep[r_keep == "fit"], keep[r_keep == "fit_es"]
    y_tr, y_es = y[r_keep == "fit"], y[r_keep == "fit_es"]
    print(f"{a.env}: fit {len(tr)}, fit_es {len(es)}, tune {int((role == 'tune').sum())} states")
    net, hist = train_supervised(X[tr], y_tr, X[es], y_es, seed=a.seed, lr=a.lr, epochs=a.epochs,
                                 class_weight=a.class_weight)
    tune = np.where(role == "tune")[0]
    cad = np.array([labels[i]["correct_at_depth"] for i in tune], bool)
    grid = penalty_grid(net, X[tune], cad, BETAS)
    name = f"supervised_{a.env}_{a.none_mode}"
    out = Path(a.out) if a.out else RESULTS / f"{name}.pt"
    meta = {"name": name, "env": a.env, "none_mode": a.none_mode, "seed": a.seed, "labels": str(a.labels),
            "features": a.features, "n_fit": int(len(tr)), "n_es": int(len(es)), "best_epoch": hist.get("best_epoch"),
            "best_es_ce": hist["best_es_ce"], "tune_grid": grid}
    save_controller(out, net, meta)
    out.with_name(out.stem + "_history.json").write_text(json.dumps(hist) + "\n")
    with open(out.with_name(out.stem + "_grid.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grid[0]))
        w.writeheader()
        w.writerows(grid)
    for g in grid:
        print(f"beta {g['beta']:.2f}: mean depth {g['mean_depth']:.2f}  tune acc {g['accuracy']:.3f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
