"""Read-only access to the frozen evaluation splits (``configs/common/eval_splits.yaml``).

    from alc.splits import sokoban_seeds, nestful_ids, nestful_samples
    sokoban_seeds("val", "easy")          # list of seeds (filtered, frozen)
    nestful_ids("val", "2")               # list of sample_ids
    nestful_samples("train")              # NestfulSample objects, all buckets
    iter_train_seeds("medium", n=350)     # usable train seeds, deterministic order
"""

from __future__ import annotations

import functools
import random
from typing import Dict, Iterator, List, Optional, Sequence

import yaml

from alc.paths import REPO_ROOT

SPLITS_FILE = REPO_ROOT / "configs" / "common" / "eval_splits.yaml"
NESTFUL_BUCKETS = ("2", "3", "4+")


@functools.lru_cache(maxsize=1)
def load_splits() -> Dict:
    with open(SPLITS_FILE, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sokoban_seeds(split: str, difficulty: str) -> List[int]:
    sp = load_splits()["sokoban"]
    if split == "train":
        raise ValueError("train seeds are a range filtered on the fly; use iter_train_seeds()")
    return list(sp[split][difficulty])


def iter_train_seeds(difficulty: str, n: Optional[int] = None, shuffle_seed: int = 0) -> Iterator[int]:
    """Usable train seeds (same filter as val/test), in a fixed shuffled order."""
    from alc.sokoban.env import inspect_seed

    lo, hi = load_splits()["sokoban"]["train"]["seed_range"]
    order = list(range(lo, hi + 1))
    random.Random(shuffle_seed).shuffle(order)
    got = 0
    for s in order:
        if inspect_seed(s, difficulty)["usable"]:
            yield s
            got += 1
            if n is not None and got >= n:
                return


def nestful_ids(split: str, bucket: Optional[str] = None) -> List[str]:
    nf = load_splits()["nestful"][split]
    buckets: Sequence[str] = [bucket] if bucket else NESTFUL_BUCKETS
    return [i for b in buckets for i in nf[b]]


def nestful_bucket_of() -> Dict[str, str]:
    nf = load_splits()["nestful"]
    return {i: b for sp in ("train", "val", "test") for b in NESTFUL_BUCKETS for i in nf[sp][b]}


@functools.lru_cache(maxsize=1)
def _all_nestful():
    from alc.nestful.official_eval import load_nestful_samples

    return {s.sample_id: s for s in load_nestful_samples()}


def nestful_samples(split: str, bucket: Optional[str] = None):
    by_id = _all_nestful()
    return [by_id[i] for i in nestful_ids(split, bucket)]
