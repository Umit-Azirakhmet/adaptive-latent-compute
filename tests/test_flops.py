import pytest

from alc.ouro.flops import (
    OURO_P_BLOCK, OURO_P_HEAD, QWEN_P_BLOCK, build_compute_info, c_compute, estimate_flops, estimate_ouro_flops,
)


def test_formula():
    assert estimate_flops(10, 3, 2, 5, 4) == 2 * 10 * 2 * 9 + 2 * 3 * 4


def test_ouro_depth4_is_4x_depth1_block_term():
    # §8 unit test: same tokens, d=4 vs d=1 (the block term scales exactly 4x).
    f1 = estimate_ouro_flops(1, 500, 0)
    f4 = estimate_ouro_flops(4, 500, 0)
    assert f4 == 4 * f1
    # With generated tokens the head term is depth-independent.
    g1, g4 = estimate_ouro_flops(1, 500, 20), estimate_ouro_flops(4, 500, 20)
    head = 2 * OURO_P_HEAD * 20
    assert (g4 - head) == pytest.approx(4 * (g1 - head))


def test_not_4x_too_low_anymore():
    # one full depth-4 pass over T tokens costs ~4 dense passes of the block
    assert estimate_ouro_flops(4, 100, 0) == 2 * OURO_P_BLOCK * 4 * 100


def test_compute_info_and_c_compute():
    ci = build_compute_info(depth=2, prompt_tokens=10, generated_tokens=5, latency_s=0.1)
    assert ci.c_compute_turn == 0.5 and ci.flops_kind == "estimate"
    gate = build_compute_info(depth=1.5, prompt_tokens=10, generated_tokens=5, latency_s=0.1, executed_depth=4)
    assert gate.flops_estimate == estimate_ouro_flops(4, 10, 5)
    dense = build_compute_info(1, 10, 5, 0.1, p_block=QWEN_P_BLOCK, d_max=1)
    assert dense.c_compute_turn is None
    assert c_compute([1, 4], [10, 10]) == pytest.approx(5 / 8)
    assert c_compute([1, 1], [3, 7]) == 0.25 and c_compute([4], [9]) == 1.0
    assert c_compute([], []) is None
