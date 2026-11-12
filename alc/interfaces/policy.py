"""Policy-engine interface (master plan §4, Gate G0). Shared by every study.

Both :class:`alc.ouro.inference.OuroEngine` and :class:`alc.qwen.inference.QwenEngine`
implement :class:`PolicyEngine`. Load them with :func:`alc.models.load_policy`.

Conventions
-----------
* A **context** is what the model conditions on for one turn: a chat message list
  (rendered with the tokenizer's chat template + generation prompt) or a raw text
  prompt, plus an optional assistant **prefill** that is part of the prompt (e.g.
  ``"<answer>"`` for Sokoban, ``"["`` for official NESTful). Environments build
  contexts (:meth:`alc.interfaces.env.Environment.context`) so every model sees the
  identical prompt.
* An **action** is the text (or token ids) the model emits *after* the prefill.
  ``logprobs(context, action)`` scores exactly those tokens, tokenized the same way
  as at generation time (prompt and action are tokenized separately and concatenated).
* ``depth`` is the number of recurrent loops (Ouro, 1..4). ``None`` = the engine's
  current depth. Dense engines ignore it.
"""

from __future__ import annotations

from dataclasses import MISSING, dataclass, field, fields
from typing import Any, Dict, List, Optional, Protocol, Sequence, Union, runtime_checkable

Message = Dict[str, str]


@dataclass
class Context:
    """One turn's conditioning input.

    Exactly one of ``messages`` / ``text`` must be set.

    Attributes:
        messages: chat messages (``{"role", "content"}``); rendered with the chat
            template and ``add_generation_prompt=True``.
        text: a raw, already-formatted prompt (used by official NESTful).
        prefill: assistant prefix appended after the prompt. Not part of the action.
        obs_text: the current observation's text (must occur in the rendered prompt);
            ``first_loop_state`` mean-pools over its tokens. Defaults to the content
            of the last user message.
    """

    messages: Optional[List[Message]] = None
    text: Optional[str] = None
    prefill: str = ""
    obs_text: Optional[str] = None

    def __post_init__(self) -> None:
        if (self.messages is None) == (self.text is None):
            raise ValueError("Context needs exactly one of `messages` or `text`")

    def observation(self) -> Optional[str]:
        if self.obs_text is not None:
            return self.obs_text
        if self.messages:
            for m in reversed(self.messages):
                if m.get("role") == "user":
                    return m.get("content")
        return None


ContextLike = Union[Context, str, Sequence[Message]]


def as_context(context: ContextLike) -> Context:
    """Normalise ``str`` (raw prompt) / message list / :class:`Context` to a :class:`Context`."""
    if isinstance(context, Context):
        return context
    if isinstance(context, str):
        return Context(text=context)
    return Context(messages=list(context))


@dataclass(init=False)
class GenerationConfig:
    """Decoding settings. Unset fields fall back to the pipeline's defaults.

    Constructor keyword arguments are remembered as *explicitly set*
    (:attr:`explicit_fields`); :func:`merge_gen_config` overlays only those on a
    pipeline's defaults, so ``GenerationConfig(max_new_tokens=64)`` changes the token
    cap and nothing else.
    """

    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    do_sample: bool = False
    repetition_penalty: float = 1.0
    stop_strings: Optional[List[str]] = None
    # Stop once the first top-level JSON array closes (prefill-aware).
    # Safer than stop_strings=[']'], which fires inside nested lists.
    stop_on_complete_json_array: bool = False
    # Stop once the first top-level JSON object closes (NESTful interactive turns).
    stop_on_complete_json_object: bool = False
    # Also stop on the chat end-of-turn token (<|im_end|>), not only on <|endoftext|>.
    stop_on_turn_end: bool = True
    # True constrained decoding via lm-format-enforcer (token masking). When enabled,
    # ``json_schema`` must be set. Does not change recurrent depth.
    constrained_decoding: bool = False
    json_schema: Optional[Dict[str, Any]] = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: D401 - dataclass-style init
        names = [f.name for f in fields(self)]
        if len(args) > len(names):
            raise TypeError(f"GenerationConfig takes at most {len(names)} positional args")
        given = dict(zip(names, args))
        dup = set(given) & set(kwargs)
        if dup:
            raise TypeError(f"GenerationConfig got multiple values for {sorted(dup)}")
        given.update(kwargs)
        unknown = set(given) - set(names)
        if unknown:
            raise TypeError(f"GenerationConfig got unexpected fields {sorted(unknown)}")
        for f in fields(self):
            if f.name in given:
                value = given[f.name]
            elif f.default is not MISSING:
                value = f.default
            else:  # pragma: no cover - no factory fields today
                value = f.default_factory()  # type: ignore[misc]
            object.__setattr__(self, f.name, value)
        object.__setattr__(self, "_explicit", frozenset(given))

    @property
    def explicit_fields(self) -> frozenset:
        return getattr(self, "_explicit", frozenset())

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def merge_gen_config(
    defaults: Union[Dict[str, Any], GenerationConfig, None],
    override: Union[Dict[str, Any], GenerationConfig, None] = None,
) -> GenerationConfig:
    """Pipeline defaults overlaid with only the fields the caller actually set.

    ``override`` may be a dict (its keys are the set fields) or a
    :class:`GenerationConfig` (its :attr:`~GenerationConfig.explicit_fields`).
    """
    names = {f.name for f in fields(GenerationConfig)}
    if isinstance(defaults, GenerationConfig):
        base = defaults.to_dict()
    else:
        base = {k: v for k, v in (defaults or {}).items() if k in names}
    if isinstance(override, GenerationConfig):
        upd = {k: getattr(override, k) for k in override.explicit_fields}
    else:
        upd = {k: v for k, v in (override or {}).items() if k in names}
    base.update(upd)
    return GenerationConfig(**base)


@dataclass
class InferenceResult:
    """Output of one ``generate`` call (one turn).

    ``text`` excludes the prefill. ``raw_ids`` are the generated token ids (the
    action tokens to pass to ``logprobs``). ``realized_loops`` holds, per generated
    token, the loop whose output produced the token (1..d; Ouro only; in gate mode
    it is < d when the exit gate fired). ``compute`` is :class:`alc.ouro.flops.ComputeInfo`
    as a dict (``flops_estimate``, ``depth``, tokens, latency, ...).
    """

    text: str
    prompt_tokens: int
    generated_tokens: int
    depth: int
    latency_s: float
    compute: Dict[str, Any]
    raw_ids: Optional[List[int]] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    prefill: str = ""
    realized_loops: Optional[List[int]] = None
    model_name: Optional[str] = None


@dataclass
class LogProbResult:
    """Log-probabilities of the action tokens under the policy.

    Attributes:
        token_logprobs: ``[T]`` float32 log π(a_t | context, a_<t) from the final loop
            (depth ``depth``). Carries grad when requested.
        action_ids: the ``T`` scored token ids.
        per_loop: ``[depth, T]`` log-probs when the final norm + LM head is applied after
            every loop k = 1..depth (Ouro, ``per_loop=True``; row ``-1`` equals
            ``token_logprobs``). ``None`` otherwise.
        depth: loops used.
    """

    token_logprobs: Any
    action_ids: List[int]
    per_loop: Optional[Any] = None
    depth: int = 1

    @property
    def total(self) -> Any:
        return self.token_logprobs.sum()


@runtime_checkable
class PolicyEngine(Protocol):
    """What every study may call on a policy. Signatures are frozen at G0.

    Attributes:
        name: e.g. ``"ouro_sft"``; ``family``: ``"ouro"`` | ``"qwen"``.
        supports_depth: True for looped models. ``d_max``: max loops (4 for Ouro, 1 dense).
        depth: current default depth. ``tokenizer`` / ``model`` / ``device``: HF objects.
    """

    name: str
    family: str
    supports_depth: bool
    d_max: int
    depth: int
    device: str

    def generate(
        self,
        context: ContextLike,
        gen_config: Optional[GenerationConfig] = None,
        *,
        depth: Optional[int] = None,
    ) -> InferenceResult:
        """Generate one action. ``depth`` (if given) applies to this call only."""
        ...

    def logprobs(
        self,
        context: ContextLike,
        action: Union[str, Sequence[int]],
        depth: Optional[int] = None,
        per_loop: bool = False,
        *,
        grad: bool = False,
    ) -> LogProbResult:
        """Log-probs of ``action`` tokens given ``context``. ``grad=True`` keeps the graph."""
        ...

    def logprobs_batch(
        self,
        contexts: Sequence[ContextLike],
        actions: Sequence[Union[str, Sequence[int]]],
        depth: Optional[int] = None,
        per_loop: bool = False,
        *,
        grad: bool = False,
    ) -> List[LogProbResult]:
        """Batched :meth:`logprobs` (right-padded single forward)."""
        ...

    def first_loop_state(self, context: ContextLike) -> Any:
        """``[hidden]`` float32: mean-pooled loop-1 hidden state over the current
        observation's tokens (RQ3 controller input). Ouro only; dense engines raise
        ``NotImplementedError``."""
        ...

    def set_depth(self, depth: int, exit_threshold: float = 1.0) -> None:
        """Set default depth. ``exit_threshold < 1`` enables the Ouro exit gate (with
        ``depth`` = max loops). Dense engines accept and ignore it."""
        ...

    def estimate_flops(self, prefill_tokens: int, generated_tokens: int, depth: Optional[int] = None) -> float:
        """§8 FLOPs estimate using parameter counts read from the loaded weights."""
        ...
