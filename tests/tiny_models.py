"""Tiny CPU models for RL unit tests (no weights downloaded or loaded).

``tiny_ouro_engine()``: a real :class:`alc.ouro.inference.OuroEngine` around a randomly
initialised 2-layer ``OuroForCausalLM`` built from the local ``modeling_ouro.py`` (so the
loop / exit-gate code under test is Ouro's own), with an RL LoRA on top like
``alc.rl.policy_setup.build_rl_policy``. Skips the test if the local Ouro dir is missing.
"""

from __future__ import annotations

import pytest
import torch


class _Tok:
    pad_token_id = 0
    eos_token_id = 1


def tiny_ouro_engine(depth: int = 4, lora: bool = True, seed: int = 0, random_lora_b: bool = True):
    from transformers import AutoConfig, AutoModelForCausalLM

    from alc.ouro.inference import OuroEngine
    from alc.paths import get_paths

    path = get_paths().base_models.get("ouro")
    if path is None or not (path / "modeling_ouro.py").is_file():
        pytest.skip("local Ouro model dir (modeling_ouro.py) not available")
    cfg = AutoConfig.from_pretrained(str(path), trust_remote_code=True)
    cfg.update(dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, layer_types=["full_attention"] * 2,
                    max_window_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16, vocab_size=64,
                    max_position_embeddings=256, total_ut_steps=depth, early_exit_threshold=1.0, use_cache=False))
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).float()
    with torch.no_grad():  # random gate so the exit PDF is not degenerate
        model.model.early_exit_gate.weight.normal_(0, 0.5)
        model.model.early_exit_gate.bias.normal_(0, 0.5)
    for p in model.parameters():
        p.requires_grad_(False)
    if lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                                 "gate_proj", "up_proj", "down_proj"]))
        if random_lora_b:  # non-trivial LoRA so gradients reach both A and B
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    torch.nn.init.normal_(p, std=0.1)
    eng = object.__new__(OuroEngine)
    eng.model = model
    eng.tokenizer = _Tok()
    eng.device = "cpu"
    eng.name = "tiny_ouro"
    eng._depth = depth
    eng.exit_threshold = 1.0
    eng._realized, eng._recording, eng._hook = [], False, None
    eng._apply(depth, 1.0)
    eng.model.eval()
    return eng
