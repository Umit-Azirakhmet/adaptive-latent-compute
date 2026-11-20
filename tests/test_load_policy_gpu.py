"""load_policy: SFT adapters load from local paths, carry their card, and generate valid actions."""
import os

import pytest
import torch

from alc.paths import get_paths

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("ALC_SKIP_GPU_TESTS") == "1", reason="needs GPU")


def _have(name):
    return (get_paths().adapters / name / "adapter_config.json").exists()


@pytest.mark.parametrize("name", ["ouro_sft", "qwen_sft"])
def test_load_policy_sft_generates(name):
    if not _have(name):
        pytest.skip(f"{name} adapter not trained yet")
    from alc.models import load_policy
    from alc.sokoban.env import SokobanTask
    from alc.splits import sokoban_seeds

    pol = load_policy(name, depth=4)
    assert pol.card and pol.card["name"] == name and pol.adapter_path.endswith(name)
    assert pol.card["base_model"]["revision"] == get_paths().base_revision(name.split("_")[0])
    env = SokobanTask()
    env.reset(sokoban_seeds("val", "easy")[0], "easy")
    res = pol.generate(env.context(), env.gen_config())
    _, _, _, info = env.step(res.text)
    assert info["valid"], res.text
    if pol.supports_depth:
        assert res.depth == 4
        pol.set_depth(2)
        assert pol.generate(env.context(), env.gen_config()).depth == 2
