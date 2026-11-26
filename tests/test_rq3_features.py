"""RQ3: loop-1 features (= first_loop_state, batch-independent) and the feature cache."""
import json

import numpy as np
import pytest
import torch

from alc.controller.cache import FeatureCache, engine_meta
from alc.controller.features import FEATURE_VERSION, Loop1Features, controller_obs_text, loop1_features
from alc.interfaces.policy import Context


@pytest.fixture(scope="module")
def eng():
    from alc.controller.testing import tiny_ouro_engine_real_tok

    try:
        return tiny_ouro_engine_real_tok(depth=3)
    except FileNotFoundError as e:
        pytest.skip(str(e))


def _contexts():
    from alc.sokoban.env import SokobanTask

    t = SokobanTask(strict_seeds=False)
    out = []
    for seed, diff in ((100000, "easy"), (100001, "medium"), (100002, "hard")):
        t.reset(seed, diff)
        out.append(t.context())
        t.step("Up</answer>")
        out.append(t.context())
    return out


def test_pooled_equals_first_loop_state_and_batch_independent(eng):
    ctxs = _contexts()
    f1 = loop1_features(eng, ctxs, batch_size=1)
    f4 = loop1_features(eng, ctxs, batch_size=4)
    assert f1.pooled.shape == (len(ctxs), 32)
    for i, c in enumerate(ctxs):
        ref = eng.first_loop_state(Context(messages=c.messages, prefill=c.prefill,
                                           obs_text=c.messages[-1]["content"])).numpy()
        np.testing.assert_allclose(f1.pooled[i], ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(f1.pooled, f4.pooled, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(f1.entropy, f4.entropy, rtol=1e-4, atol=1e-5)
    assert (f1.entropy >= 0).all() and ((f1.maxprob > 0) & (f1.maxprob <= 1)).all()
    assert (f1.obs_tokens < f1.prompt_tokens).all()
    assert eng.depth == 3 and eng.exit_threshold == 1.0  # restored


def test_entropy_matches_full_forward_loop1(eng):
    ctx = _contexts()[0]
    f = loop1_features(eng, [ctx])
    ids = torch.tensor([eng.encode_prompt(ctx)])
    eng._apply(1, 1.0)
    try:
        logits = eng._causal()(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, -1].float()
    finally:
        eng._apply(3, 1.0)
    lp = torch.log_softmax(logits, -1)
    assert abs(float(-(lp.exp() * lp).sum()) - f.entropy[0]) < 1e-4


def test_cache_roundtrip_resume_and_meta_check(tmp_path, eng):
    meta = engine_meta(eng)
    assert meta["feature_version"] == FEATURE_VERSION and meta["dtype"] == "float32"
    c = FeatureCache(tmp_path / "c")
    c.init(meta)
    f = Loop1Features(np.random.rand(3, 4).astype(np.float32), np.ones(3, np.float32), np.ones(3, np.float32),
                      np.arange(3), np.arange(3))
    c.append(["a", "b", "c"], f)
    c.append(["c", "d"], Loop1Features(*(x[:2] for x in (f.pooled, f.entropy, f.maxprob, f.prompt_tokens,
                                                           f.obs_tokens))))
    assert c.done_hashes() == {"a", "b", "c", "d"}
    z = c.load(meta)
    assert len(z["state_hash"]) == 5 and z["index"]["c"] == 2  # duplicate keeps first row
    np.testing.assert_array_equal(c.rows(z, ["b", "d"]), [1, 4])
    with pytest.raises(KeyError):
        c.rows(z, ["zz"])
    with pytest.raises(ValueError):
        c.load({**meta, "backbone": "other"})
    with pytest.raises(ValueError):
        FeatureCache(tmp_path / "c").init({**meta, "adapter_sha256": "x"})
    assert json.loads((tmp_path / "c/meta.json").read_text())["backbone"] == "tiny_ouro_realtok"


def test_cache_features_script_on_saved_states(tmp_path, eng, monkeypatch):
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "experiments/rq3_depth_controller/scripts"))
    sys.path.insert(0, str(root / "experiments/rq1_depth_sweep/scripts"))
    import cache_features as cf
    from run_eval_b import prompt_hash

    rows = []
    for i, c in enumerate(_contexts()[:3]):
        ph = prompt_hash(c.messages, c.prefill)
        rows.append({"env": "sokoban", "state_hash": ph, "prompt_hash": ph, "messages": c.messages,
                     "prefill": c.prefill, "instance_id": f"x{i}", "turn_idx": 0})
    p = tmp_path / "s.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows + rows[:1]))  # one duplicate line
    st = cf.unique_states(p)
    assert len(st) == 3
    cache = FeatureCache(tmp_path / "f")
    assert cf.run(eng, st, cache, shard=2, log=lambda *a, **k: None) == 3
    assert cf.run(eng, st, cache, shard=2, log=lambda *a, **k: None) == 0  # resume: nothing left
    z = cache.load(engine_meta(eng))
    ref = loop1_features(eng, _contexts()[:3])
    np.testing.assert_allclose(z["features"].pooled[cache.rows(z, [r["state_hash"] for r in rows])], ref.pooled,
                               rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError):
        cf.feature_dir("../x")


def test_span_ignores_env_obs_text():
    c = Context(messages=[{"role": "user", "content": "old"}, {"role": "assistant", "content": "a"},
                          {"role": "user", "content": "grid + legend"}], prefill="<answer>", obs_text="grid")
    assert controller_obs_text(c) == "grid + legend"
    assert controller_obs_text(Context(text="raw", obs_text="r")) == "r"
