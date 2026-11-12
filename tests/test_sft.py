from alc.sft.train import SFTConfig, Tokenized, lr_at, micro_batches


def _t(i, n):
    return Tokenized(str(i), [0] * n, n - 2, 2, "sokoban")


def test_micro_batches_partition_the_step():
    cfg = SFTConfig(micro_batch_tokens=1000)
    batch = [_t(i, n) for i, n in enumerate([100, 900, 50, 400, 300, 120, 80, 600])]
    mbs = micro_batches(batch, cfg)
    ids = sorted(x.id for mb in mbs for x in mb)
    assert ids == sorted(b.id for b in batch)                       # same examples, each once
    assert all(max(len(x.input_ids) for x in mb) * len(mb) <= 1000 or len(mb) == 1 for mb in mbs)


def test_cosine_schedule():
    cfg = SFTConfig(lr=1e-4, warmup_ratio=0.1)
    assert lr_at(0, 100, cfg) == 1e-5 and abs(lr_at(9, 100, cfg) - 1e-4) < 1e-12
    assert lr_at(99, 100, cfg) < 1e-6
