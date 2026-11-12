import pytest

from alc.interfaces import (
    Context, Environment, GenerationConfig, LossFn, PolicyEngine, as_context, check_info, merge_gen_config,
)
from alc.ouro.inference import GenerationConfig as LegacyGC


def test_legacy_import_is_same_class():
    assert LegacyGC is GenerationConfig


def test_generation_config_tracks_explicit_fields():
    g = GenerationConfig(max_new_tokens=7)
    assert g.max_new_tokens == 7 and g.do_sample is False
    assert g.explicit_fields == {"max_new_tokens"}
    assert GenerationConfig(64).explicit_fields == {"max_new_tokens"}
    with pytest.raises(TypeError):
        GenerationConfig(bogus=1)
    # legacy pattern used by scripts: GenerationConfig(**{k: v ... in __dataclass_fields__})
    g2 = GenerationConfig(**{k: v for k, v in g.__dict__.items() if k in GenerationConfig.__dataclass_fields__})
    assert g2.max_new_tokens == 7


def test_context_normalisation():
    assert as_context("raw").text == "raw"
    c = as_context([{"role": "system", "content": "s"}, {"role": "user", "content": "obs"}])
    assert c.observation() == "obs"
    with pytest.raises(ValueError):
        Context()


def test_check_info():
    check_info({"valid": True, "success": False, "turn_type": "routine"})
    with pytest.raises(KeyError):
        check_info({"valid": True})
    with pytest.raises(ValueError):
        check_info({"valid": True, "success": False, "turn_type": "other"})


def test_protocols_are_runtime_checkable():
    class L:
        name = "grpo"
        def __call__(self, policy, batch):
            return 0.0, {}
    assert isinstance(L(), LossFn)
    assert not isinstance(object(), PolicyEngine)
    assert not isinstance(object(), Environment)
