"""Ouro-1.4B policy engine: fixed recurrent depth, exit-gate mode, per-loop log-probs.

Uses the official HF implementation (``trust_remote_code=True``) loaded from the local
path in ``configs/common/paths.yaml`` (``base_models.ouro``), never from the hub.

Depth control (01_common_setup §2):

* fixed depth ``d``: ``total_ut_steps = d`` and ``early_exit_threshold = 1.0``
  (mirrored onto ``model.model.total_ut_steps`` and the ``OuroForCausalLM``
  attribute that the forward actually reads);
* exit gate: ``set_depth(4, exit_threshold=t)`` with ``t < 1``. In the HF code all
  ``total_ut_steps`` loops still run; the gate only selects which loop's output
  produces each token. We log that *realized* loop per token
  (``InferenceResult.realized_loops``) while FLOPs use the executed loops.

The KV cache (``UniversalTransformerCache``) is created per ``generate`` call with
``num_layers × total_ut_steps`` slots, and the full history is re-encoded every turn,
so changing depth between turns is safe (unit-tested).

Requires ``transformers==4.57.1`` (4.54.1 hits the ``UniversalTransformerCache.key_cache`` bug).
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
from transformers import AutoConfig

from alc.engine_base import HFPolicyEngine
from alc.interfaces.policy import ContextLike, GenerationConfig, InferenceResult  # noqa: F401 (re-export)
from alc.ouro.flops import ComputeInfo
from alc.paths import get_paths, set_hf_offline

HUB_MODEL_ID = "ByteDance/Ouro-1.4B"


@contextlib.contextmanager
def ouro_batched_cache_fix(causal: Any) -> Iterator[None]:
    """Make left-padded batched ``generate`` build correct decode-step masks for Ouro.

    ``UniversalTransformerCache`` skips ``Cache.__init__`` and keeps ``layers == []``, so HF's
    ``create_causal_mask`` asks the base ``Cache.get_mask_sizes``, gets kv_length = 1 and builds a
    ``[B, 1, 1, 1]`` mask at every decode step: with padding it crashes (or masks wrongly).
    Inside this scope the cache class reports its real length. Unpadded batch-of-one generation
    needs no mask, so the sequential path is unaffected (and this scope is only entered by the
    batched path). The model files are not modified.
    """
    import sys

    mod = sys.modules.get(type(causal).__module__)
    cls = getattr(mod, "UniversalTransformerCache", None)
    if cls is None:  # pragma: no cover - not an Ouro module
        yield
        return

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int = 0) -> Tuple[int, int]:
        return self.get_seq_length(0) + int(cache_position.shape[0]), 0

    had = "get_mask_sizes" in cls.__dict__
    old = cls.__dict__.get("get_mask_sizes")
    cls.get_mask_sizes = get_mask_sizes
    try:
        yield
    finally:
        if had:
            cls.get_mask_sizes = old
        else:
            del cls.get_mask_sizes


def exit_pdf_from_gates(gates: Sequence[torch.Tensor]) -> torch.Tensor:
    """Exit PDF over loops from per-loop gate logits (``[..., 1]`` or ``[...]`` each) -> ``[..., d]``.

    Same formula as ``OuroForCausalLM.forward`` (modeling_ouro.py): λ_i = σ(gate_i),
    p_i = λ_i ∏_{j<i} (1 − λ_j) for i < d, and the last loop takes the remaining mass.
    """
    rem = None
    pdf = []
    for i, g in enumerate(gates):
        g = g.squeeze(-1) if g.dim() > 0 and g.shape[-1] == 1 else g
        lam = torch.sigmoid(g.float())
        if rem is None:
            rem = torch.ones_like(lam)
        if i < len(gates) - 1:
            pdf.append(lam * rem)
            rem = rem * (1.0 - lam)
        else:
            pdf.append(rem)
    return torch.stack(pdf, -1)


def _default_model_path() -> str:
    return str(get_paths().base_models["ouro"])


# Backward-compatible name: resolves to the local path from paths.yaml at call time.
DEFAULT_MODEL_ID = None


class OuroEngine(HFPolicyEngine):
    """Ouro causal LM wrapper implementing :class:`alc.interfaces.policy.PolicyEngine`."""

    family = "ouro"
    supports_depth = True
    d_max = 4

    def __init__(
        self,
        model_id: Optional[Union[str, Path]] = None,
        depth: int = 4,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        trust_remote_code: bool = True,
        *,
        name: Optional[str] = None,
        exit_threshold: float = 1.0,
    ):
        if depth not in (1, 2, 3, 4):
            raise ValueError(f"Fixed depth must be in {{1,2,3,4}}, got {depth}")
        set_hf_offline()
        if model_id is None or str(model_id) == HUB_MODEL_ID:
            model_id = _default_model_path()
        config = AutoConfig.from_pretrained(str(model_id), trust_remote_code=trust_remote_code)
        config.total_ut_steps = depth
        config.early_exit_threshold = 1.0
        self._depth = depth
        self.exit_threshold = 1.0
        self._realized: List[int] = []
        self._recording = False
        super().__init__(
            model_id, device=device, dtype=dtype, trust_remote_code=trust_remote_code,
            name=name or "ouro_base", config=config,
        )
        self._hook = None
        self._install_exit_hook()
        self.set_depth(depth, exit_threshold=exit_threshold)

    # ------------------------------------------------------------ model access
    def _causal(self) -> Any:
        m = self.model
        while hasattr(m, "get_base_model") and m is not m.get_base_model():
            m = m.get_base_model()
        return m

    def _core(self) -> Any:
        return self._causal().model

    def _install_exit_hook(self) -> None:
        if self._hook is not None:
            self._hook.remove()
        self._hook = self._core().register_forward_hook(self._exit_hook)

    def _exit_hook(self, module: Any, args: Any, out: Any) -> None:
        if not self._recording or not isinstance(out, tuple) or len(out) < 3:
            return
        gates = out[2]
        if not gates:
            return
        with torch.no_grad():
            g = torch.stack([x[:, -1, 0].float() for x in gates], -1)  # [B, loops] last position
            lam = torch.sigmoid(g)
            rem = torch.ones_like(lam[:, 0])
            pdf = []
            for i in range(lam.shape[-1]):
                if i < lam.shape[-1] - 1:
                    pdf.append(lam[:, i] * rem)
                    rem = rem * (1 - lam[:, i])
                else:
                    pdf.append(rem)
            cum = torch.cumsum(torch.stack(pdf, -1), -1)
            hit = cum >= float(self._causal().early_exit_threshold)
            step = torch.argmax(hit.float(), -1)
            step[~hit.any(-1)] = lam.shape[-1] - 1
        self._realized.append(int(step[0].item()) + 1)

    # ------------------------------------------------------------------ depth
    @property
    def depth(self) -> int:
        return self._depth

    @depth.setter
    def depth(self, value: int) -> None:
        self.set_depth(value, exit_threshold=self.exit_threshold)

    @property
    def gate_mode(self) -> bool:
        return self.exit_threshold < 1.0

    def _apply(self, depth: int, threshold: float) -> None:
        causal = self._causal()
        causal.config.total_ut_steps = depth
        causal.config.early_exit_threshold = threshold
        causal.early_exit_threshold = threshold  # the attribute OuroForCausalLM.forward reads
        core = causal.model
        if hasattr(core, "total_ut_steps"):
            core.total_ut_steps = depth
        core.config.total_ut_steps = depth

    def set_depth(self, depth: int, exit_threshold: float = 1.0) -> None:
        """Change recurrent depth without reloading weights.

        ``exit_threshold < 1`` enables the exit gate with ``depth`` as the max loops
        (01_common_setup §2 uses depth 4 with thresholds 0.3/0.5/0.7/0.9).
        """
        if depth not in (1, 2, 3, 4):
            raise ValueError(f"depth must be in {{1,2,3,4}} (trained at 4; never > 4), got {depth}")
        if not (0.0 < exit_threshold <= 1.0):
            raise ValueError(f"exit_threshold must be in (0, 1], got {exit_threshold}")
        self._depth = depth
        self.exit_threshold = float(exit_threshold)
        self._apply(depth, self.exit_threshold)

    @contextlib.contextmanager
    def _depth_scope(self, depth: Optional[int]) -> Iterator[int]:
        if depth is None or depth == self._depth:
            yield self._depth
            return
        old = self._depth
        self.set_depth(depth, exit_threshold=self.exit_threshold)
        try:
            yield depth
        finally:
            self.set_depth(old, exit_threshold=self.exit_threshold)

    def _batched_generation_scope(self) -> Any:
        return ouro_batched_cache_fix(self._causal())

    def _on_generate_start(self) -> None:
        self._realized = []
        self._recording = True

    def _on_generate_end(self, n_generated: int) -> Tuple[Optional[List[int]], Dict[str, Any]]:
        self._recording = False
        realized = self._realized[:n_generated]
        mean = (sum(realized) / len(realized)) if realized else None
        self._last_realized_mean = mean
        extra: Dict[str, Any] = {
            "executed_depth": self._depth,
            "exit_threshold": self.exit_threshold,
            "realized_depth_mean": mean,
        }
        return realized, extra

    def compute_info(self, depth: int, prompt_tokens: int, generated_tokens: int, latency_s: float,
                     *, executed_depth: Optional[int] = None, notes: str = "") -> ComputeInfo:
        # In gate mode the realized (selected) depth defines C_compute; FLOPs use executed loops.
        realized = getattr(self, "_last_realized_mean", None) if self.gate_mode else None
        return super().compute_info(
            realized if realized is not None else depth, prompt_tokens, generated_tokens, latency_s,
            executed_depth=executed_depth, notes=notes,
        )

    def _compute_notes(self, gen: GenerationConfig) -> str:
        return (
            f"model={self.name}; total_ut_steps={self._causal().config.total_ut_steps}; "
            f"early_exit_threshold={self.exit_threshold}; "
            f"constrained_decoding={bool(gen.constrained_decoding)}"
        )

    # -------------------------------------------------------- hidden states
    def _loop_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[torch.Tensor]:
        """All loops' post-norm hidden states (what the LM head reads), ``[B, T, H]`` each."""
        return self._loop_hidden_and_gates(input_ids, attention_mask)[0]

    def _loop_hidden_and_gates(self, input_ids: torch.Tensor,
                               attention_mask: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Per-loop hidden states and exit-gate logits (``[B, T, 1]`` each) from one forward."""
        out = self._core()(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return list(out[1]), list(out[2])

    def _final_hidden_and_gates(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                                depth: int) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        if self.gate_mode:
            raise NotImplementedError("logprobs in exit-gate mode are undefined; use fixed depth (gate off)")
        hs, gates = self._loop_hidden_and_gates(input_ids, attention_mask)
        assert len(hs) == depth == len(gates), (len(hs), len(gates), depth)
        return hs, gates

    def _final_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, depth: int,
                      per_loop: bool) -> List[torch.Tensor]:
        if self.gate_mode:
            raise NotImplementedError("logprobs in exit-gate mode are undefined; use fixed depth (gate off)")
        hs = self._loop_hidden(input_ids, attention_mask)
        assert len(hs) == depth, (len(hs), depth)
        return hs if per_loop else hs[-1:]

    def first_loop_state(self, context: ContextLike) -> torch.Tensor:
        """Mean-pooled loop-1 hidden state over the current observation's tokens.

        Loop 1 does not depend on later loops (they run after it), so this runs a single
        loop (depth 1). Returns a ``[hidden]`` float32 tensor on the engine device.
        """
        text, ctx = self.render_prompt(context)
        obs = ctx.observation()
        enc = self.tokenizer(text, return_offsets_mapping=True)
        ids = enc["input_ids"]
        if obs:
            start = text.rfind(obs)
            if start < 0:
                raise ValueError("observation text not found in the rendered prompt")
            end = start + len(obs)
            idx = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > start and a < end and b > a]
        else:
            idx = list(range(len(ids)))
        if not idx:
            raise ValueError("observation span maps to no tokens")
        t_ids = torch.tensor([ids], device=self.device)
        mask = torch.ones_like(t_ids)
        with torch.no_grad(), self._depth_scope(1):
            old_thr = self.exit_threshold
            self._apply(1, 1.0)
            try:
                h = self._loop_hidden(t_ids, mask)[0][0]
            finally:
                self._apply(1, old_thr)
        return h.index_select(0, torch.tensor(idx, device=self.device)).float().mean(0)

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
            # Fixed token count: never stop early, so counts depend only on depth.
            gen = GenerationConfig(
                max_new_tokens=max_new_tokens, do_sample=False, temperature=0.0, stop_on_turn_end=False
            )
            gen_kwargs_extra = {"min_new_tokens": max_new_tokens}
            self._extra_generate_kwargs = gen_kwargs_extra
            result = self.generate(prompt, gen_config=gen)
        finally:
            self._extra_generate_kwargs = {}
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
            # exact: (1 prefill + generated-1 decode) forwards x d loops x L layers
            "layer_calls_exact": layer_calls["n"] == self.depth * num_layers * result.generated_tokens,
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
        gen = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, temperature=0.0,
                               stop_on_turn_end=False)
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
