"""RL checkpoint root (alc.paths.rl_checkpoint_root) and checkpoint saving (RQ2.2 item 6)."""

import json
import os
import stat
from types import SimpleNamespace

import pytest

from alc.paths import REPO_ROOT, get_paths, load_paths, rl_checkpoint_root
from alc.rl.config import GRPOConfig, load_config
from alc.rl.policy_setup import check_not_protected, make_group_readable, save_checkpoint


def _paths(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text(f"model_root: {tmp_path}\nbase_models: {{ouro: base/O}}\nadapters: adapters\noutputs: {tmp_path}/out\n")
    return load_paths(f, env={})


def test_root_precedence(tmp_path):
    p = _paths(tmp_path)
    assert rl_checkpoint_root(None, p, env={}) == tmp_path / "out" / "checkpoints"          # RQ2.1 default
    assert rl_checkpoint_root("rl", p, env={}) == tmp_path / "adapters" / "rl"              # config key
    assert rl_checkpoint_root("/abs/x", p, env={}).as_posix() == "/abs/x"
    assert rl_checkpoint_root("rl", p, env={"ALC_RL_CKPT_ROOT": "/env/root"}).as_posix() == "/env/root"
    assert rl_checkpoint_root("rl", p, env={"ALC_RL_CKPT_ROOT": "outputs/x"}) == REPO_ROOT / "outputs" / "x"


def test_rq22_configs_use_adapters_rl_and_rq21_is_unchanged():
    for name in ("grpo_sokoban", "grpo_nestful", "rltt_sokoban", "rltt_nestful", "rltt_linear_w_sokoban",
                 "rltt_uniform_sokoban"):
        cfg = load_config(f"experiments/rq2_2_ouro_grpo_rltt/configs/{name}.yaml")
        assert rl_checkpoint_root(cfg.ckpt_root, env={}) == get_paths().adapters / "rl"
    cfg = load_config("experiments/rq2_1_qwen_grpo/configs/grpo_sokoban.yaml")
    assert cfg.ckpt_root is None


def test_protected_sft_dirs():
    a = get_paths().adapters
    for bad in (a, a / "ouro_sft", a / "qwen_sft" / "step_0001"):
        with pytest.raises(ValueError):
            check_not_protected(bad)
    check_not_protected(a / "rl" / "some_run")


def test_save_checkpoint_layout_card_and_group_permissions(tmp_path):
    class M:
        def save_pretrained(self, d):
            open(os.path.join(d, "adapter_config.json"), "w").write("{}")

    eng = SimpleNamespace(model=M(), family="ouro", gpu="cpu",
                          rl_parent={"name": "ouro_sft", "adapter": "/x/ouro_sft", "family": "ouro"})
    old = os.umask(0o077)  # private by default
    try:
        d = save_checkpoint(eng, tmp_path / "root" / "run_steps" / "step_0050", GRPOConfig(run_id="rq22_t"), step=50)
    finally:
        os.umask(old)
    card = json.loads((d / "ALC_CARD.json").read_text())
    assert card["parent_adapter"] == "/x/ouro_sft" and card["step"] == 50
    for q in (d, d.parent, d.parent.parent):
        assert q.stat().st_mode & (stat.S_IRGRP | stat.S_IXGRP) == stat.S_IRGRP | stat.S_IXGRP, q
    for f in d.iterdir():
        assert f.stat().st_mode & stat.S_IRGRP and not f.stat().st_mode & stat.S_IXGRP


def test_group_readable_keeps_exec_bit_semantics(tmp_path):
    x = tmp_path / "x.sh"
    x.write_text("")
    x.chmod(0o700)
    make_group_readable(tmp_path)
    assert stat.S_IMODE(x.stat().st_mode) == 0o750
