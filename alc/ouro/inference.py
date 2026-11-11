"""Unified Ouro-1.4B inference with configurable fixed recurrent depth.

Uses the official Hugging Face implementation (`trust_remote_code=True`) and
`config.total_ut_steps` / `early_exit_threshold` as documented on
https://huggingface.co/ByteDance/Ouro-1.4B.

For fixed depth ``d``, we set:
  - ``total_ut_steps = d``
  - ``early_exit_threshold = 1.0``  (disable adaptive early exit)

Requires ``transformers==4.57.1`` (working pin after merged KV-cache fix;
model-card ``4.54.1`` guidance is stale — see HF discussion #14).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from alc.ouro.flops import build_compute_info


DEFAULT_MODEL_ID = "ByteDance/Ouro-1.4B"


@dataclass
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    do_sample: bool = False
    repetition_penalty: float = 1.0
    stop_strings: Optional[List[str]] = None
    # When True, stop once a top-level JSON array in the generated suffix closes.
    # Safer than stop_strings=[']'] which can fire inside nested lists.
    stop_on_complete_json_array: bool = False
    # True constrained decoding via lm-format-enforcer (token masking).
    # When enabled, ``json_schema`` must be set. Does not change recurrent depth.
    constrained_decoding: bool = False
    json_schema: Optional[Dict[str, Any]] = None


@dataclass
class InferenceResult:
    text: str
    prompt_tokens: int
    generated_tokens: int
    depth: int
    latency_s: float
    compute: Dict[str, Any]
    raw_ids: Optional[List[int]] = None
    meta: Dict[str, Any] = field(default_factory=dict)


class OuroEngine:
    """Per-process Ouro causal LM wrapper with fixed recurrent depth."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        depth: int = 4,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        trust_remote_code: bool = True,
    ):
        if depth not in (1, 2, 3, 4):
            raise ValueError(f"Fixed depth must be in {{1,2,3,4}}, got {depth}")
        self.model_id = model_id
        self.depth = depth
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.bfloat16 if self.device.startswith("cuda") else torch.float32)

        config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        config.total_ut_steps = depth
        config.early_exit_threshold = 1.0

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            config=config,
            trust_remote_code=trust_remote_code,
            dtype=self.dtype,
            device_map=None,
        )
        self.model.to(self.device)
        self.model.eval()

        # Mirror depth onto runtime modules that read it during forward.
        if hasattr(self.model, "model") and hasattr(self.model.model, "total_ut_steps"):
            self.model.model.total_ut_steps = depth
        if hasattr(self.model, "config"):
            self.model.config.total_ut_steps = depth
            self.model.config.early_exit_threshold = 1.0

    def set_depth(self, depth: int) -> None:
        """Change fixed recurrent depth without reloading weights."""
        if depth not in (1, 2, 3, 4):
            raise ValueError(f"Fixed depth must be in {{1,2,3,4}}, got {depth}")
        self.depth = depth
        self.model.config.total_ut_steps = depth
        self.model.config.early_exit_threshold = 1.0
        if hasattr(self.model, "model") and hasattr(self.model.model, "total_ut_steps"):
            self.model.model.total_ut_steps = depth

    def _build_generate_kwargs(self, gen: GenerationConfig) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "max_new_tokens": gen.max_new_tokens,
            "do_sample": gen.do_sample,
            "repetition_penalty": gen.repetition_penalty,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if gen.do_sample:
            kwargs["temperature"] = max(gen.temperature, 1e-5)
            kwargs["top_p"] = gen.top_p
            if gen.top_k and gen.top_k > 0:
                kwargs["top_k"] = gen.top_k
        else:
            # Deterministic greedy decoding.
            kwargs["do_sample"] = False
            kwargs["temperature"] = None
            kwargs["top_p"] = None
        # Optional decoding stops. Prefer stop_on_complete_json_array for NESTful
        # official lists; raw stop_strings=[']'] can fire inside nested arrays.
        if gen.stop_strings:
            kwargs["stop_strings"] = list(gen.stop_strings)
            kwargs["tokenizer"] = self.tokenizer
        return kwargs

    @torch.inference_mode()
    def generate(
        self,
        prompt: Union[str, List[Dict[str, str]]],
        gen_config: Optional[GenerationConfig] = None,
        *,
        apply_chat_template: Optional[bool] = None,
    ) -> InferenceResult:
        gen_config = gen_config or GenerationConfig()
        if isinstance(prompt, list):
            text_prompt = self.tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True
            )
        elif apply_chat_template:
            text_prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text_prompt = prompt

        inputs = self.tokenizer(text_prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        gen_kwargs = self._build_generate_kwargs(gen_config)
        constrained_meta: Dict[str, Any] = {
            "constrained_decoding": bool(gen_config.constrained_decoding),
        }
        if gen_config.constrained_decoding:
            if not gen_config.json_schema:
                raise ValueError(
                    "GenerationConfig.constrained_decoding=True requires json_schema"
                )
            from alc.constrained.enforcer import (
                build_prefix_allowed_tokens_fn,
                library_info,
            )

            gen_kwargs["prefix_allowed_tokens_fn"] = build_prefix_allowed_tokens_fn(
                self.tokenizer, gen_config.json_schema
            )
            constrained_meta.update(library_info())
            constrained_meta["schema_keys"] = sorted(gen_config.json_schema.keys())
        if gen_config.stop_on_complete_json_array:
            from transformers import StoppingCriteriaList

            from alc.nestful.stopping import make_json_array_stopping_criteria

            gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                make_json_array_stopping_criteria(self.tokenizer, prompt_tokens)
            )

        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        out = self.model.generate(**inputs, **gen_kwargs)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)
        latency = time.perf_counter() - t0

        gen_ids = out[0][prompt_tokens:]
        generated_tokens = int(gen_ids.numel())
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        compute = build_compute_info(
            depth=self.depth,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            latency_s=latency,
            notes=(
                f"model={self.model_id}; total_ut_steps={self.model.config.total_ut_steps}; "
                f"early_exit_threshold={getattr(self.model.config, 'early_exit_threshold', None)}; "
                f"constrained_decoding={bool(gen_config.constrained_decoding)}"
            ),
        )
        return InferenceResult(
            text=text,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            depth=self.depth,
            latency_s=latency,
            compute=compute.to_dict(),
            raw_ids=gen_ids.tolist(),
            meta={"prompt": text_prompt, **constrained_meta},
        )

    def generate_turn(
        self,
        messages: Sequence[Dict[str, str]],
        gen_config: Optional[GenerationConfig] = None,
    ) -> InferenceResult:
        """Per-turn chat generation from a message list."""
        return self.generate(list(messages), gen_config=gen_config)

    def count_recurrent_passes(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 8,
    ) -> Dict[str, Any]:
        """Count actual Universal Transformer loop iterations during generate.

        Hooks decoder-layer forwards and records the ``current_ut`` kwarg from
        the official Ouro implementation's UT loop
        (``for current_ut in range(self.total_ut_steps)``). This verifies that
        ``total_ut_steps`` changes recurrent computation, not only wall time.
        """
        ut_seen: List[int] = []
        layer_calls = {"n": 0}

        def _layer_hook(module, args, kwargs):
            layer_calls["n"] += 1
            if "current_ut" in kwargs and kwargs["current_ut"] is not None:
                ut_seen.append(int(kwargs["current_ut"]))
            return None

        handles = []
        layers = getattr(getattr(self.model, "model", None), "layers", None)
        if layers is None:
            raise RuntimeError("Cannot locate Ouro decoder layers for UT instrumentation")
        for layer in layers:
            handles.append(layer.register_forward_pre_hook(_layer_hook, with_kwargs=True))

        try:
            gen = GenerationConfig(
                max_new_tokens=max_new_tokens, do_sample=False, temperature=0.0
            )
            result = self.generate(prompt, gen_config=gen)
        finally:
            for h in handles:
                h.remove()

        unique_uts = sorted(set(ut_seen))
        num_layers = len(layers)
        # Each generated forward (and the prefill) runs d UT steps × L layers.
        expected_ut_ids = list(range(self.depth))
        return {
            "configured_depth": self.depth,
            "config_total_ut_steps": int(self.model.config.total_ut_steps),
            "model_total_ut_steps_attr": int(
                getattr(getattr(self.model, "model", self.model), "total_ut_steps", -1)
            ),
            "observed_ut_ids": unique_uts,
            "observed_ut_count": len(unique_uts),
            "layer_forward_calls": layer_calls["n"],
            "num_layers": num_layers,
            "generated_tokens": result.generated_tokens,
            "prompt_tokens": result.prompt_tokens,
            "latency_s": result.latency_s,
            "ut_ids_match_depth": unique_uts == expected_ut_ids,
            "layer_calls_scale_ok": layer_calls["n"] >= self.depth * num_layers,
        }

    def verify_depth_changes_compute(
        self,
        prompt: str = "Explain briefly what 2+2 equals.",
        depths: Sequence[int] = (1, 2, 3, 4),
        max_new_tokens: int = 32,
    ) -> Dict[str, Any]:
        """Verify depth changes recurrent UT computation and correlates with latency.

        Primary evidence: hooked ``current_ut`` IDs and layer-forward counts scale
        with ``total_ut_steps``. Secondary: synchronized wall-clock latency and
        analytical FLOP estimates increase with depth.
        """
        gen = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, temperature=0.0)
        rows = []
        original = self.depth
        # Warmup
        self.set_depth(depths[0])
        _ = self.generate(prompt, gen_config=gen)

        for d in depths:
            self.set_depth(d)
            # Timed generate (second run) + instrumented short generate for UT counts.
            _ = self.generate(prompt, gen_config=gen)
            r = self.generate(prompt, gen_config=gen)
            counts = self.count_recurrent_passes(prompt, max_new_tokens=min(8, max_new_tokens))
            rows.append(
                {
                    "depth": d,
                    "latency_s": r.latency_s,
                    "prompt_tokens": r.prompt_tokens,
                    "generated_tokens": r.generated_tokens,
                    "flops_estimate": r.compute["flops_estimate"],
                    "config_total_ut_steps": int(self.model.config.total_ut_steps),
                    "observed_ut_ids": counts["observed_ut_ids"],
                    "observed_ut_count": counts["observed_ut_count"],
                    "layer_forward_calls": counts["layer_forward_calls"],
                    "ut_ids_match_depth": counts["ut_ids_match_depth"],
                    "layer_calls_scale_ok": counts["layer_calls_scale_ok"],
                }
            )
        self.set_depth(original)

        latencies = [row["latency_s"] for row in rows]
        layer_calls = [row["layer_forward_calls"] for row in rows]
        ut_counts = [row["observed_ut_count"] for row in rows]
        increasing = all(latencies[i] <= latencies[i + 1] * 1.15 for i in range(len(latencies) - 1))
        depth_effect = latencies[-1] > latencies[0] * 1.2 if len(latencies) >= 2 else False
        ut_scales = ut_counts == list(depths)
        layer_scales = all(
            layer_calls[i] < layer_calls[i + 1] for i in range(len(layer_calls) - 1)
        ) if len(layer_calls) >= 2 else False
        all_ut_match = all(row["ut_ids_match_depth"] for row in rows)
        recurrent_verified = ut_scales and all_ut_match and layer_scales
        return {
            "rows": rows,
            "latency_mostly_nondecreasing": increasing,
            "depth4_vs_depth1_effect": depth_effect,
            "ut_count_matches_depths": ut_scales,
            "layer_calls_increase_with_depth": layer_scales,
            "all_ut_ids_match_configured_depth": all_ut_match,
            "recurrent_compute_verified": recurrent_verified,
            "verified": recurrent_verified and depth_effect,
            "verification_method": (
                "primary=hooked current_ut + layer forward counts; "
                "secondary=cuda-synchronized latency"
            ),
        }
