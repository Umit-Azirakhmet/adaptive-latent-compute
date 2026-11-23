"""Shared Hugging Face policy-engine machinery for OuroEngine and QwenEngine.

Implements the :class:`alc.interfaces.policy.PolicyEngine` contract except the
depth-specific parts, which subclasses provide:

* ``_depth_scope(depth)``: context manager applying a per-call depth;
* ``_final_hidden(input_ids, attention_mask, depth, per_loop)``: hidden states fed to
  the LM head (list over loops for looped models);
* ``_on_generate_start()`` / ``_on_generate_end()``: realized-loop bookkeeping.
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch

from alc.interfaces.policy import (
    Context,
    ContextLike,
    GenerationConfig,
    InferenceResult,
    LogProbResult,
    as_context,
)
from alc.ouro.flops import ComputeInfo, ParamCounts, build_compute_info, count_params
from alc.paths import resolve_device, set_hf_offline

TURN_END_TOKENS = ("<|im_end|>",)


def gpu_name(device: Optional[str] = None) -> str:
    """Human-readable accelerator name for the ``gpu`` log field."""
    if device and not str(device).startswith("cuda"):
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    idx = torch.device(device).index if device else None
    return torch.cuda.get_device_name(idx if idx is not None else torch.cuda.current_device())


class HFPolicyEngine:
    family = "base"
    supports_depth = False
    d_max = 1

    def __init__(
        self,
        model_id: Union[str, Path],
        *,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        trust_remote_code: bool = False,
        name: Optional[str] = None,
        config: Any = None,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        set_hf_offline()
        self.model_id = str(model_id)
        self.name = name or Path(self.model_id).name
        self.device = resolve_device(device)
        self.dtype = dtype or (torch.bfloat16 if self.device.startswith("cuda") else torch.float32)
        self.trust_remote_code = trust_remote_code
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=trust_remote_code)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs: Dict[str, Any] = {"trust_remote_code": trust_remote_code, "dtype": self.dtype, "device_map": None}
        if config is not None:
            kwargs["config"] = config
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        self.model.to(self.device)
        self.model.eval()
        self.gpu = gpu_name(self.device)
        self.adapter_path: Optional[str] = None
        self.refresh_param_counts()
        vocab = self.tokenizer.get_vocab()
        self._turn_end_ids = [vocab[t] for t in TURN_END_TOKENS if t in vocab]

    # ------------------------------------------------------------------ helpers
    def refresh_param_counts(self) -> ParamCounts:
        self.param_counts = count_params(self.model)
        return self.param_counts

    @property
    def depth(self) -> int:  # dense default; OuroEngine overrides with an attribute
        return 1

    @contextlib.contextmanager
    def _depth_scope(self, depth: Optional[int]) -> Iterator[int]:
        yield 1

    def _batched_generation_scope(self) -> Any:
        """Context entered around batched (left-padded) ``model.generate`` calls (no-op here)."""
        return contextlib.nullcontext()

    def _on_generate_start(self) -> None:
        pass

    def _on_generate_end(self, n_generated: int) -> Tuple[Optional[List[int]], Dict[str, Any]]:
        return None, {}

    def set_depth(self, depth: int, exit_threshold: float = 1.0) -> None:
        """Dense models have no depth; accepted and ignored."""

    def render_prompt(self, context: ContextLike, *, apply_chat_template: Optional[bool] = None) -> Tuple[str, Context]:
        """Return ``(prompt_text_including_prefill, Context)``."""
        ctx = as_context(context)
        if ctx.messages is not None:
            text = self.tokenizer.apply_chat_template(ctx.messages, tokenize=False, add_generation_prompt=True)
        elif apply_chat_template:
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": ctx.text}], tokenize=False, add_generation_prompt=True
            )
        else:
            text = ctx.text  # type: ignore[assignment]
        return text + (ctx.prefill or ""), ctx

    def encode_prompt(self, context: ContextLike) -> List[int]:
        text, _ = self.render_prompt(context)
        return self.tokenizer(text)["input_ids"]

    def encode_action(self, action: Union[str, Sequence[int]]) -> List[int]:
        if isinstance(action, str):
            return self.tokenizer(action, add_special_tokens=False)["input_ids"]
        return [int(t) for t in action]

    def estimate_flops(self, prefill_tokens: int, generated_tokens: int, depth: Optional[int] = None) -> float:
        from alc.ouro.flops import estimate_flops

        d = self.depth if (depth is None or not self.supports_depth) else depth
        return estimate_flops(self.param_counts.block, self.param_counts.head, d, prefill_tokens, generated_tokens)

    def compute_info(self, depth: int, prompt_tokens: int, generated_tokens: int, latency_s: float,
                     *, executed_depth: Optional[int] = None, notes: str = "") -> ComputeInfo:
        return build_compute_info(
            depth=depth,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            latency_s=latency_s,
            p_block=self.param_counts.block,
            p_head=self.param_counts.head,
            d_max=self.d_max,
            executed_depth=executed_depth,
            notes=notes,
        )

    # --------------------------------------------------------------- generation
    def _build_generate_kwargs(self, gen: GenerationConfig, prompt_tokens: int = 0, prefill: str = "") -> Dict[str, Any]:
        eos: List[int] = [self.tokenizer.eos_token_id]
        if gen.stop_on_turn_end:
            eos += [i for i in self._turn_end_ids if i not in eos]
        kwargs: Dict[str, Any] = {
            "max_new_tokens": gen.max_new_tokens,
            "do_sample": gen.do_sample,
            "repetition_penalty": gen.repetition_penalty,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": eos if len(eos) > 1 else eos[0],
        }
        if gen.do_sample:
            kwargs["temperature"] = max(gen.temperature, 1e-5)
            kwargs["top_p"] = gen.top_p
            if gen.top_k and gen.top_k > 0:
                kwargs["top_k"] = gen.top_k
        else:
            kwargs["do_sample"] = False
            kwargs["temperature"] = None
            kwargs["top_p"] = None
            kwargs["top_k"] = None
        if gen.stop_strings:
            kwargs["stop_strings"] = list(gen.stop_strings)
            kwargs["tokenizer"] = self.tokenizer
        criteria = []
        if gen.stop_on_complete_json_array:
            from alc.nestful.stopping import make_json_array_stopping_criteria

            criteria += make_json_array_stopping_criteria(self.tokenizer, prompt_tokens, prefix=prefill)
        if gen.stop_on_complete_json_object:
            from alc.nestful.stopping import make_json_object_stopping_criteria

            criteria += make_json_object_stopping_criteria(self.tokenizer, prompt_tokens, prefix=prefill)
        if criteria:
            from transformers import StoppingCriteriaList

            kwargs["stopping_criteria"] = StoppingCriteriaList(criteria)
        return kwargs

    @torch.inference_mode()
    def generate(
        self,
        prompt: ContextLike,
        gen_config: Optional[GenerationConfig] = None,
        *,
        depth: Optional[int] = None,
        apply_chat_template: Optional[bool] = None,
    ) -> InferenceResult:
        gen_config = gen_config or GenerationConfig()
        text_prompt, ctx = self.render_prompt(prompt, apply_chat_template=apply_chat_template)
        inputs = self.tokenizer(text_prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        with self._depth_scope(depth) as used_depth:
            gen_kwargs = self._build_generate_kwargs(gen_config, prompt_tokens, ctx.prefill or "")
            meta: Dict[str, Any] = {"constrained_decoding": bool(gen_config.constrained_decoding)}
            if gen_config.constrained_decoding:
                if not gen_config.json_schema:
                    raise ValueError("GenerationConfig.constrained_decoding=True requires json_schema")
                from alc.constrained.enforcer import build_prefix_allowed_tokens_fn, library_info

                gen_kwargs["prefix_allowed_tokens_fn"] = build_prefix_allowed_tokens_fn(
                    self.tokenizer, gen_config.json_schema
                )
                meta.update(library_info())
                meta["schema_keys"] = sorted(gen_config.json_schema.keys())

            self._on_generate_start()
            if self.device.startswith("cuda"):
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            gen_kwargs.update(getattr(self, "_extra_generate_kwargs", None) or {})
            out = self.model.generate(**inputs, **gen_kwargs)
            if self.device.startswith("cuda"):
                torch.cuda.synchronize(self.device)
            latency = time.perf_counter() - t0

            gen_ids = out[0][prompt_tokens:]
            generated_tokens = int(gen_ids.numel())
            realized, extra = self._on_generate_end(generated_tokens)
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            meta.update(extra)
            executed = extra.get("executed_depth")
            compute = self.compute_info(
                used_depth, prompt_tokens, generated_tokens, latency, executed_depth=executed,
                notes=self._compute_notes(gen_config),
            )
        meta["prompt"] = text_prompt
        meta["gpu"] = self.gpu
        return InferenceResult(
            text=text,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            depth=used_depth,
            latency_s=latency,
            compute=compute.to_dict(),
            raw_ids=gen_ids.tolist(),
            meta=meta,
            prefill=ctx.prefill or "",
            realized_loops=realized,
            model_name=self.name,
        )

    def _compute_notes(self, gen: GenerationConfig) -> str:
        return f"model={self.name}; constrained_decoding={bool(gen.constrained_decoding)}"

    def generate_turn(self, messages: Sequence[Dict[str, str]], gen_config: Optional[GenerationConfig] = None,
                      *, depth: Optional[int] = None) -> InferenceResult:
        """Per-turn chat generation from a message list."""
        return self.generate(list(messages), gen_config=gen_config, depth=depth)

    # ---------------------------------------------------------------- log-probs
    def _final_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, depth: int,
                      per_loop: bool) -> List[torch.Tensor]:
        """Hidden states that feed the LM head: ``[h]`` (dense) or one per loop."""
        raise NotImplementedError

    def _lm_head(self) -> torch.nn.Module:
        m = self.model
        while hasattr(m, "get_base_model") and m is not m.get_base_model():
            m = m.get_base_model()
        return m.lm_head

    def logprobs(self, context: ContextLike, action: Union[str, Sequence[int]], depth: Optional[int] = None,
                 per_loop: bool = False, *, grad: bool = False) -> LogProbResult:
        return self.logprobs_batch([context], [action], depth=depth, per_loop=per_loop, grad=grad)[0]

    def logprobs_batch(self, contexts: Sequence[ContextLike], actions: Sequence[Union[str, Sequence[int]]],
                       depth: Optional[int] = None, per_loop: bool = False, *, grad: bool = False) -> List[LogProbResult]:
        if len(contexts) != len(actions):
            raise ValueError("contexts and actions must have the same length")
        if per_loop and not self.supports_depth:
            raise NotImplementedError(f"per_loop log-probs are not supported for {self.family}")
        seqs, spans = [], []
        for ctx, act in zip(contexts, actions):
            p = self.encode_prompt(ctx)
            a = self.encode_action(act)
            if not a:
                raise ValueError("empty action")
            seqs.append(p + a)
            spans.append((len(p), len(a)))
        T = max(len(s) for s in seqs)
        pad = self.tokenizer.pad_token_id
        ids = torch.full((len(seqs), T), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), T), dtype=torch.long)
        for i, s in enumerate(seqs):  # right padding keeps positions of real tokens exact
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        head = self._lm_head()
        ctx_mgr = contextlib.nullcontext() if grad else torch.no_grad()
        results: List[LogProbResult] = []
        with ctx_mgr, self._depth_scope(depth) as used_depth:
            hiddens = self._final_hidden(ids, mask, used_depth, per_loop)
            for i, (pl, al) in enumerate(spans):
                pos = torch.arange(pl - 1, pl + al - 1, device=self.device)  # positions predicting action tokens
                tgt = ids[i, pl : pl + al]
                rows = []
                for h in hiddens:
                    logits = head(h[i].index_select(0, pos)).float()
                    rows.append(torch.log_softmax(logits, -1).gather(-1, tgt[:, None]).squeeze(-1))
                results.append(
                    LogProbResult(
                        token_logprobs=rows[-1],
                        action_ids=tgt.tolist(),
                        per_loop=torch.stack(rows, 0) if per_loop else None,
                        depth=used_depth,
                    )
                )
        return results
