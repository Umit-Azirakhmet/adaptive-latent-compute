"""Task-instance curricula for RL (RQ2.1 §2). Instances only, never labels.

Config shape (fractions of total training steps; first phase whose ``until`` > progress wins)::

    curriculum:
      phases:
        - {until: 0.3, mix: {easy: 1.0}}
        - {until: 0.7, mix: {easy: 0.5, medium: 0.5}}
        - {until: 1.0, mix: {easy: 0.4, medium: 0.4, hard: 0.2}}

``mix: natural`` (NESTful) samples uniformly over all train instances, i.e. buckets by
their natural frequency. Sampling is deterministic per ``(seed, step)``, so a resumed run
draws the same tasks.

* Sokoban: seeds drawn uniformly from the train range (``eval_splits.yaml``), rejected with
  the same usability filter as val/test (no RAGEN re-seed; BFS-optimal ≤ max turns).
* NESTful: the frozen 70% train split, sampled with replacement.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

Instance = Tuple[Union[int, str], str]  # (seed or sample_id, difficulty)

DEFAULT_PHASES = {
    "sokoban": [
        {"until": 0.3, "mix": {"easy": 1.0}},
        {"until": 0.7, "mix": {"easy": 0.5, "medium": 0.5}},
        {"until": 1.0, "mix": {"easy": 0.4, "medium": 0.4, "hard": 0.2}},
    ],
    "nestful": [
        {"until": 0.3, "mix": {"2": 1.0}},
        {"until": 1.0, "mix": "natural"},
    ],
}


class Curriculum:
    def __init__(self, phases: Sequence[Dict[str, Any]], total_steps: int, seed: int = 0) -> None:
        if not phases:
            raise ValueError("curriculum needs at least one phase")
        ends = [float(p["until"]) for p in phases]
        if ends != sorted(ends) or ends[-1] < 1.0:
            raise ValueError(f"phase 'until' values must increase and end at 1.0, got {ends}")
        self.phases = list(phases)
        self.total_steps = max(1, int(total_steps))
        self.seed = int(seed)

    def phase_index(self, step: int) -> int:
        prog = step / self.total_steps
        for i, p in enumerate(self.phases):
            if prog < float(p["until"]):
                return i
        return len(self.phases) - 1

    def mix(self, step: int) -> Union[str, Dict[str, float]]:
        return self.phases[self.phase_index(step)]["mix"]

    def rng(self, step: int) -> random.Random:
        return random.Random(f"curriculum-{self.seed}-{step}")

    def sample(self, step: int, n: int) -> List[Instance]:
        raise NotImplementedError

    @staticmethod
    def _pick_bucket(rng: random.Random, mix: Dict[str, float]) -> str:
        keys = sorted(mix)
        return rng.choices(keys, weights=[float(mix[k]) for k in keys], k=1)[0]


class SokobanCurriculum(Curriculum):
    def __init__(self, phases: Sequence[Dict[str, Any]], total_steps: int, seed: int = 0,
                 seed_range: Optional[Tuple[int, int]] = None,
                 is_usable: Optional[Callable[[int, str], bool]] = None, max_tries: int = 200) -> None:
        super().__init__(phases, total_steps, seed)
        if seed_range is None:
            from alc.splits import load_splits

            seed_range = tuple(load_splits()["sokoban"]["train"]["seed_range"])  # type: ignore[assignment]
        self.lo, self.hi = int(seed_range[0]), int(seed_range[1])
        self._is_usable = is_usable or _SokobanUsability()
        self._cache: Dict[Tuple[int, str], bool] = {}
        self.max_tries = max_tries

    def usable(self, seed: int, difficulty: str) -> bool:
        key = (seed, difficulty)
        if key not in self._cache:
            self._cache[key] = bool(self._is_usable(seed, difficulty))
        return self._cache[key]

    def sample(self, step: int, n: int) -> List[Instance]:
        rng = self.rng(step)
        mix = self.mix(step)
        if not isinstance(mix, dict):
            raise ValueError("Sokoban curriculum needs an explicit difficulty mix")
        out: List[Instance] = []
        for _ in range(n):
            diff = self._pick_bucket(rng, mix)
            for _try in range(self.max_tries):
                s = rng.randint(self.lo, self.hi)
                if self.usable(s, diff):
                    out.append((s, diff))
                    break
            else:
                raise RuntimeError(f"no usable {diff} Sokoban seed after {self.max_tries} draws")
        return out


class _SokobanUsability:
    """Usability check reusing one SokobanTask (RAGEN envs are cached per difficulty)."""

    def __init__(self) -> None:
        self._task = None

    def __call__(self, seed: int, difficulty: str) -> bool:
        from alc.sokoban.env import SokobanTask, UnusableSeed

        if self._task is None:
            self._task = SokobanTask(strict_seeds=True)
        try:
            self._task.reset(seed, difficulty)
            return True
        except UnusableSeed:
            return False


class NestfulCurriculum(Curriculum):
    def __init__(self, phases: Sequence[Dict[str, Any]], total_steps: int, seed: int = 0,
                 ids_by_bucket: Optional[Dict[str, List[str]]] = None) -> None:
        super().__init__(phases, total_steps, seed)
        if ids_by_bucket is None:
            from alc.splits import NESTFUL_BUCKETS, nestful_ids

            ids_by_bucket = {b: nestful_ids("train", b) for b in NESTFUL_BUCKETS}
        self.ids_by_bucket = {b: sorted(v) for b, v in ids_by_bucket.items() if v}
        self.all_ids = [(i, b) for b in sorted(self.ids_by_bucket) for i in self.ids_by_bucket[b]]

    def sample(self, step: int, n: int) -> List[Instance]:
        rng = self.rng(step)
        mix = self.mix(step)
        out: List[Instance] = []
        for _ in range(n):
            if mix == "natural":
                out.append(rng.choice(self.all_ids))
            else:
                b = self._pick_bucket(rng, mix)  # type: ignore[arg-type]
                out.append((rng.choice(self.ids_by_bucket[b]), b))
        return out


def make_curriculum(env: str, spec: Optional[Dict[str, Any]], total_steps: int, seed: int = 0, **kw: Any) -> Curriculum:
    phases = (spec or {}).get("phases") or DEFAULT_PHASES["nestful" if env.startswith("nestful") else "sokoban"]
    if env == "sokoban":
        return SokobanCurriculum(phases, total_steps, seed, **kw)
    if env.startswith("nestful"):
        return NestfulCurriculum(phases, total_steps, seed, **kw)
    raise ValueError(f"no curriculum for env {env!r}")
