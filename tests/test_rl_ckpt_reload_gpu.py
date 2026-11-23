"""A saved Ouro RL checkpoint reloads with load_policy (SFT parent merged first) and plays Sokoban (RQ2.2 item 6)."""
import os

import pytest
import torch

from alc.paths import get_paths, rl_checkpoint_root

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("ALC_SKIP_GPU_TESTS") == "1", reason="needs GPU")]


def test_rl_checkpoint_reloads_under_configurable_root_and_runs_an_episode(tmp_path, monkeypatch):
    if not (get_paths().adapters / "ouro_sft" / "adapter_config.json").exists():
        pytest.skip("ouro_sft not available")
    from alc.models import load_policy
    from alc.rl.config import load_config
    from alc.rl.policy_setup import build_rl_policy, save_checkpoint
    from alc.rl.rollout import EnvPool, collect_episodes, make_env_factory
    from alc.splits import sokoban_seeds

    monkeypatch.setenv("ALC_RL_CKPT_ROOT", str(tmp_path / "rl"))
    cfg = load_config("experiments/rq2_2_ouro_grpo_rltt/configs/grpo_sokoban.yaml")
    pol = build_rl_policy(cfg)
    with torch.no_grad():  # a visibly non-zero RL adapter, so a lost adapter would be noticed
        torch.manual_seed(0)
        for n, p in pol.model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 1e-3)
    saved = {n.replace(".default", ""): p.detach().cpu().clone() for n, p in pol.model.named_parameters()
             if "lora_" in n and p.requires_grad}
    root = rl_checkpoint_root(cfg.ckpt_root)
    assert root == tmp_path / "rl"
    d = save_checkpoint(pol, root / cfg.run_id, cfg, step=1)
    del pol
    torch.cuda.empty_cache()

    # un-merged reload: exactly the saved RL LoRA, on top of the merged SFT parent
    tr = load_policy(d, trainable=True, depth=4)
    assert tr.parent_adapter_path.endswith("ouro_sft")
    got = {n.replace(".default", ""): p.detach().cpu() for n, p in tr.model.named_parameters() if "lora_" in n}
    assert got.keys() == saved.keys() and saved
    for n in saved:
        assert torch.equal(got[n].float(), saved[n].float()), n
    del tr
    torch.cuda.empty_cache()

    # merged inference reload: one Sokoban val episode
    ev = load_policy(d, depth=4)
    eps = collect_episodes(ev, EnvPool(make_env_factory("sokoban")), [(sokoban_seeds("val", "easy")[0], "easy")],
                           greedy=True, depth=4, batched=False)
    assert len(eps) == 1 and eps[0].turns
    assert all(t.depth == 4 for t in eps[0].turns)
    assert any(t.info.get("valid") for t in eps[0].turns)
