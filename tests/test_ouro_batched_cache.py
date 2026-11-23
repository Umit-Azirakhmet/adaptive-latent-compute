"""Left-padded batched Ouro generation == row-by-row generation (tiny Ouro, CPU; RQ2.2 item 5)."""

import torch

from alc.ouro.inference import ouro_batched_cache_fix
from tiny_models import tiny_ouro_engine

ROWS = [[5, 6, 7, 8, 9, 10], [11, 12], [13, 14, 15, 16]]


def _batch():
    L = max(map(len, ROWS))
    ids = torch.tensor([[0] * (L - len(r)) + r for r in ROWS])
    mask = torch.tensor([[0] * (L - len(r)) + [1] * len(r) for r in ROWS])
    return ids, mask, L


def _gen(eng, ids, mask, n=6):
    return eng.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=n, min_new_tokens=n, do_sample=False,
                              use_cache=True, pad_token_id=0, eos_token_id=1)[:, ids.shape[1]:].tolist()


def test_batched_left_padded_matches_sequential_with_the_fix():
    eng = tiny_ouro_engine(depth=4)
    seq = [_gen(eng, torch.tensor([r]), torch.ones(1, len(r), dtype=torch.long))[0] for r in ROWS]
    ids, mask, _ = _batch()
    with eng._batched_generation_scope():
        assert _gen(eng, ids, mask) == seq
        # inside the scope the unpadded single-row path is unchanged as well
        assert [_gen(eng, torch.tensor([r]), torch.ones(1, len(r), dtype=torch.long))[0] for r in ROWS] == seq


def test_scope_patches_and_restores_the_cache_class():
    import sys

    eng = tiny_ouro_engine(depth=4)
    cls = sys.modules[type(eng._causal()).__module__].UniversalTransformerCache
    before = cls.get_mask_sizes
    with ouro_batched_cache_fix(eng._causal()):
        assert "get_mask_sizes" in cls.__dict__
        c = cls(8)
        c.update(torch.zeros(1, 1, 5, 4), torch.zeros(1, 1, 5, 4), 0)
        assert c.get_mask_sizes(torch.tensor([5]), 0) == (6, 0)
    assert "get_mask_sizes" not in cls.__dict__ and cls.get_mask_sizes is before
