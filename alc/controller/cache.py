"""Loop-1 feature cache keyed by ``state_hash`` (θ is frozen, so features are reusable; spec §4).

Layout: ``<dir>/meta.json`` + ``<dir>/part_XXXXX.npz`` shards (written as extraction goes, so an
interrupted run resumes). Loading checks the meta (backbone, adapter hash, dtype, feature version)
against what the caller expects and refuses a mismatch.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from alc.controller.features import FEATURE_VERSION, Loop1Features

CHECK_KEYS = ("backbone", "adapter_sha256", "dtype", "feature_version")


def adapter_sha256(adapter_path: Optional[str]) -> Optional[str]:
    """sha256 over the adapter's weight file(s); ``None`` for no adapter."""
    if not adapter_path:
        return None
    p = Path(adapter_path)
    files = sorted(p.glob("*.safetensors")) or sorted(p.glob("*.bin"))
    if not files:
        return None
    h = hashlib.sha256()
    for f in files:
        with open(f, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
    return h.hexdigest()


def engine_meta(engine: Any) -> Dict[str, Any]:
    """Meta describing the backbone that produced the features."""
    import torch

    dtype = next(engine.model.parameters()).dtype
    return {"backbone": getattr(engine, "name", None),
            "adapter_sha256": adapter_sha256(getattr(engine, "adapter_path", None)),
            "parent_adapter_sha256": adapter_sha256(getattr(engine, "parent_adapter_path", None)),
            "dtype": str(dtype).replace("torch.", ""), "feature_version": FEATURE_VERSION,
            "torch": torch.__version__}


class FeatureCache:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @property
    def meta_path(self) -> Path:
        return self.root / "meta.json"

    def parts(self) -> List[Path]:
        return sorted(self.root.glob("part_*.npz"))

    def init(self, meta: Dict[str, Any]) -> None:
        """Create the cache or check that an existing one has the same meta."""
        self.root.mkdir(parents=True, exist_ok=True)
        if self.meta_path.exists():
            self.check(meta)
        else:
            self.meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    def check(self, expected: Dict[str, Any]) -> Dict[str, Any]:
        have = json.loads(self.meta_path.read_text())
        bad = {k: (have.get(k), expected.get(k)) for k in CHECK_KEYS if k in expected and have.get(k) != expected[k]}
        if bad:
            raise ValueError(f"feature cache {self.root} was built with a different backbone/config: {bad}")
        return have

    def done_hashes(self) -> set:
        out: set = set()
        for p in self.parts():
            with np.load(p, allow_pickle=False) as z:
                out.update(z["state_hash"].tolist())
        return out

    def append(self, state_hashes: Sequence[str], feats: Loop1Features) -> Path:
        if len(state_hashes) != len(feats):
            raise ValueError("state_hashes and features must align")
        p = self.root / f"part_{len(self.parts()):05d}.npz"
        tmp = self.root / f"tmp_{p.stem}.npz"
        np.savez(tmp, state_hash=np.array(list(state_hashes), dtype=str), pooled=feats.pooled,
                 entropy=feats.entropy, maxprob=feats.maxprob, prompt_tokens=feats.prompt_tokens,
                 obs_tokens=feats.obs_tokens)
        tmp.replace(p)  # atomic: an interrupted write leaves only a tmp_ file, ignored by parts()
        return p

    def load(self, expected: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """``{"state_hash": [N], "features": Loop1Features, "index": {hash: row}, "meta": {...}}``.

        Duplicate hashes (resumed runs) keep the first row.
        """
        meta = self.check(expected) if expected else json.loads(self.meta_path.read_text())
        hs: List[str] = []
        parts: List[Loop1Features] = []
        for p in self.parts():
            with np.load(p, allow_pickle=False) as z:
                hs.extend(z["state_hash"].tolist())
                parts.append(Loop1Features(z["pooled"], z["entropy"], z["maxprob"], z["prompt_tokens"],
                                           z["obs_tokens"]))
        if not parts:
            raise FileNotFoundError(f"feature cache {self.root} is empty")
        feats = Loop1Features.concat(parts)
        index: Dict[str, int] = {}
        for i, h in enumerate(hs):
            index.setdefault(h, i)
        return {"state_hash": hs, "features": feats, "index": index, "meta": meta}

    def rows(self, loaded: Dict[str, Any], hashes: Iterable[str]) -> np.ndarray:
        idx = loaded["index"]
        missing = [h for h in hashes if h not in idx]
        if missing:
            raise KeyError(f"{len(missing)} states not in the feature cache, e.g. {missing[:3]}")
        return np.array([idx[h] for h in hashes], np.int64)
