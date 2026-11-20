import json

import pytest

from alc.jsonlog.jsonl_logger import REQUIRED_FIELDS, EpisodeRecord, JSONLLogger, TurnRecord, episode_record_from_turns

NEW_TURN_FIELDS = ["run_id", "study", "model", "method", "depth_policy", "gpu", "split", "difficulty", "seed",
                   "role", "turn_type", "correct", "C_compute_turn", "flops_estimate", "valid_format"]
EPISODE_FIELDS = ["run_id", "sample_id", "solved", "turns", "invalid_turns", "tokens_gen", "tokens_prefill",
                  "depths_per_turn", "C_compute", "flops_estimate", "latency_s", "gpu"]


def _turn(i, depth, gen, valid=True):
    return TurnRecord(benchmark="ragen_sokoban", sample_id="s1", turn=i, observation="o", action="Up",
                      depth=depth, generated_tokens=gen, prompt_tokens=100, latency_s=0.5, run_id="r",
                      gpu="A100", flops_estimate=10.0, valid_format=valid, compute={"depth": depth})


def test_turn_schema_has_all_fields():
    d = _turn(0, 2, 3).to_dict()
    for k in list(REQUIRED_FIELDS) + NEW_TURN_FIELDS:
        assert k in d
    assert d["role"] == "single"


def test_episode_aggregation(tmp_path):
    ep = episode_record_from_turns([_turn(0, 1, 10), _turn(1, 4, 10, valid=False)], solved=True)
    d = ep.to_dict()
    for k in EPISODE_FIELDS:
        assert k in d
    assert ep.turns == 2 and ep.invalid_turns == 1 and ep.tokens_gen == 20 and ep.tokens_prefill == 200
    assert ep.C_compute == pytest.approx((1 * 10 + 4 * 10) / (4 * 20))
    assert ep.flops_estimate == 20.0 and ep.gpu == "A100" and ep.latency_s == 1.0
    dense = episode_record_from_turns([_turn(0, 1, 5)], solved=False, d_max=None)
    assert dense.C_compute is None
    with JSONLLogger(str(tmp_path / "x.jsonl")) as lg:
        lg.log(_turn(0, 1, 1)); lg.log(ep)
    rows = [json.loads(l) for l in open(tmp_path / "x.jsonl")]
    assert rows[1]["record_type"] == "episode" and rows[0]["turn"] == 0
