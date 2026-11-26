"""Tiny CPU Ouro engine with the real local Ouro tokenizer (tests and the CPU smoke run only).

Random weights: 2 layers, hidden 32, vocab = the tokenizer's, so prompts, chat template, observation
spans and stop tokens are the real ones while everything runs in seconds on a CPU.
"""

from __future__ import annotations

from typing import Any

import torch


def tiny_ouro_engine_real_tok(depth: int = 4, seed: int = 0) -> Any:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from alc.engine_base import TURN_END_TOKENS
    from alc.ouro.flops import count_params
    from alc.ouro.inference import OuroEngine
    from alc.paths import get_paths, set_hf_offline

    set_hf_offline()
    path = get_paths().base_models.get("ouro")
    if path is None or not (path / "modeling_ouro.py").is_file():
        raise FileNotFoundError("local Ouro model dir (modeling_ouro.py, tokenizer) not available")
    tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(str(path), trust_remote_code=True)
    cfg.update(dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, layer_types=["full_attention"] * 2,
                    max_window_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                    vocab_size=len(tok), max_position_embeddings=8192, total_ut_steps=depth,
                    early_exit_threshold=1.0, use_cache=True))
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).float()
    with torch.no_grad():
        model.model.early_exit_gate.weight.normal_(0, 0.5)
        model.model.early_exit_gate.bias.normal_(0, 0.5)
    for p in model.parameters():
        p.requires_grad_(False)
    eng = object.__new__(OuroEngine)
    eng.model, eng.tokenizer, eng.device, eng.dtype = model, tok, "cpu", torch.float32
    eng.name, eng.model_id, eng.trust_remote_code = "tiny_ouro_realtok", str(path), True
    eng.gpu, eng.adapter_path, eng.card = "cpu", None, None
    eng._depth, eng.exit_threshold = depth, 1.0
    eng._realized, eng._recording, eng._hook = [], False, None
    eng._extra_generate_kwargs = {}
    vocab = tok.get_vocab()
    eng._turn_end_ids = [vocab[t] for t in TURN_END_TOKENS if t in vocab]
    eng.param_counts = count_params(model)
    eng._install_exit_hook()
    eng.set_depth(depth)
    model.eval()
    return eng
